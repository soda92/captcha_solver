"""Anonymous gateway fetching with pacing, session refresh and a daily cap."""

from __future__ import annotations

import hashlib
import json
import os
import re
import ssl
import threading
import time
from pathlib import Path

import requests
import requests.adapters
import urllib3

from .config import image_suffix, load_fetch_state, save_fetch_state

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# The gateway's anonymous sid expires after a couple of minutes; refresh well
# before that and retry once if a request still comes back as "会话无效".
SESSION_TTL = 60.0
FAILURE_BACKOFF = 30.0


class BaseFetcher:
    """Shared pacing, daily cap and persistence; subclasses fetch bytes."""

    def __init__(
        self,
        gateway: str,
        verify,
        inbox: Path,
        interval: float,
        jitter: float,
        max_per_day: int,
        logf,
        session_factory=None,
    ):
        self.gateway = gateway.rstrip("/")
        self.verify = verify
        self.inbox = inbox
        self.interval = max(5.0, float(interval))
        self.jitter = max(0.0, float(jitter))
        self.max_per_day = max(0, int(max_per_day))
        self.logf = logf
        self._session_factory = session_factory or requests.Session
        self._lock = threading.Lock()
        self._session = None
        self._session_at = 0.0
        self._backoff_until = 0.0
        self._failures = 0
        self._last = 0.0
        self.last_image = ""

    def retry_after(self) -> float:
        state = load_fetch_state(self.inbox)
        if self._last <= 0:
            self._last = float(state.get("last_unix", 0) or 0)
        remaining = self.interval - (time.time() - self._last)
        return max(0.0, remaining, self._backoff_until - time.time())

    def daily_allowed(self) -> bool:
        state = load_fetch_state(self.inbox)
        today = time.strftime("%Y-%m-%d")
        if state.get("date") != today:
            return True
        if self.max_per_day <= 0:
            return True
        return int(state.get("count", 0)) < self.max_per_day

    def _fetch_image(self) -> bytes:
        raise NotImplementedError

    def _on_fetch_failure(self) -> None:
        """Hook for subclasses; called before the error is re-raised."""

    def _metadata(self) -> dict:
        """Extra index fields for the fetched image (e.g. a bound cgid)."""
        return {}

    def fetch(self) -> Path | None:
        with self._lock:
            if self.retry_after() > 0 or not self.daily_allowed():
                return None
            try:
                data = self._fetch_image()
            except Exception:
                self._failures += 1
                delay = min(
                    FAILURE_BACKOFF * (2 ** (self._failures - 1)), 300.0
                )
                self._backoff_until = time.time() + delay
                self.logf(
                    f"fetch failed ({self._failures}x); backing off {delay:.0f}s"
                )
                self._on_fetch_failure()
                raise
            suffix = image_suffix(data)
            if not suffix:
                self._failures += 1
                delay = min(FAILURE_BACKOFF * (2 ** (self._failures - 1)), 300.0)
                self._backoff_until = time.time() + delay
                self._on_fetch_failure()
                snippet = data[:120].decode("utf-8", "replace").replace("\n", " ")
                raise RuntimeError(f"gateway did not return an image: {snippet}")

            digest = hashlib.sha256(data).hexdigest()
            name = f"{int(time.time())}-{digest[:12]}.{suffix}"
            path = self.inbox / name
            path.write_bytes(data)
            os.chmod(path, 0o600)
            record = {
                "file": name,
                "sha256": digest,
                "gateway": self.gateway,
                "bytes": len(data),
                "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            }
            record.update(self._metadata())
            with (self.inbox / "index.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            os.chmod(self.inbox / "index.jsonl", 0o600)

            state = load_fetch_state(self.inbox)
            today = time.strftime("%Y-%m-%d")
            if state.get("date") != today:
                state = {"date": today, "count": 0}
            state["count"] = int(state.get("count", 0)) + 1
            state["last_unix"] = int(time.time())
            save_fetch_state(self.inbox, state)
            self._last = time.time()
            self._failures = 0
            self.last_image = name
            self.logf(f"fetched {name} ({len(data)} bytes, {state['count']} today)")
            return path


class AtrustFetcher(BaseFetcher):
    """aTrust graph/check CAPTCHA via the anonymous authConfig + checkCode."""

    def _open_session(self) -> None:
        session = self._session_factory()
        session.headers["User-Agent"] = "vpngui-captcha-labeler/1.0"
        config = session.get(
            self.gateway + "/passport/v1/public/authConfig",
            verify=self.verify,
            timeout=15,
        )
        config.raise_for_status()
        self._session = session
        self._session_at = time.time()
        self.logf(f"anonymous session established with {self.gateway}")

    def _ensure_session(self, force: bool = False) -> None:
        if force or self._session is None or time.time() - self._session_at > SESSION_TTL:
            self._open_session()

    def _check_code(self) -> bytes:
        response = self._session.get(
            self.gateway + "/passport/v1/public/checkCode",
            params={"rnd": str(int(time.time() * 1000))},
            verify=self.verify,
            timeout=15,
        )
        response.raise_for_status()
        return response.content

    @staticmethod
    def _session_error(data: bytes) -> str:
        try:
            payload = json.loads(data)
        except (ValueError, TypeError):
            return ""
        if payload.get("code"):
            return f"{payload.get('message', 'error')} (code {payload.get('code')})"
        return ""

    def _fetch_image(self) -> bytes:
        self._ensure_session()
        data = self._check_code()
        if image_suffix(data):
            return data
        self.logf("gateway rejected the session; re-authenticating")
        self._ensure_session(force=True)
        data = self._check_code()
        if not image_suffix(data):
            reason = self._session_error(data)
            snippet = data[:120].decode("utf-8", "replace").replace("\n", " ")
            raise RuntimeError(f"gateway did not return an image: {reason or snippet}")
        return data


class LegacyTLSAdapter(requests.adapters.HTTPAdapter):
    """VONE gateways still negotiate TLS 1.0 with weak ciphers."""

    def init_poolmanager(self, connections, maxsize, block=False, **kwargs):
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE
        context.minimum_version = ssl.TLSVersion.TLSv1
        context.set_ciphers("DEFAULT@SECLEVEL=0")
        self.poolmanager = urllib3.PoolManager(
            num_pools=connections,
            maxsize=maxsize,
            block=block,
            ssl_context=context,
            cert_reqs="CERT_NONE",
            assert_hostname=False,
            **kwargs,
        )


class VoneFetcher(BaseFetcher):
    """TopSec VONE text CAPTCHA: anonymous /vone/login/gid, 200x60 PNG."""

    def _open_session(self) -> None:
        session = self._session_factory()
        session.trust_env = False  # the legacy gateway is reachable directly
        session.mount("https://", LegacyTLSAdapter())
        session.headers["User-Agent"] = "vpngui-captcha-labeler/1.0"
        self._session = session
        self._session_at = time.time()

    def _on_fetch_failure(self) -> None:
        # A dropped connection usually means the gateway is throttling or the
        # TLS session went stale; start fresh next time.
        self._session = None

    def _fetch_image(self) -> bytes:
        if self._session is None:
            self._open_session()
        gateway = self.gateway
        if "://" not in gateway:
            gateway = "https://" + gateway
        response = self._session.get(
            gateway + "/vone/login/gid", timeout=15, verify=False
        )
        response.raise_for_status()
        data = response.content
        if not image_suffix(data):
            snippet = data[:120].decode("utf-8", "replace").replace("\n", " ")
            raise RuntimeError(f"gateway did not return an image: {snippet}")
        return data

    def _metadata(self) -> dict:
        cookie = ""
        if self._session is not None:
            cookie = self._session.cookies.get("cgid") or ""
        return {"cgid": cookie} if cookie else {}

    @staticmethod
    def _parse_login_response(body: bytes) -> tuple[int, str]:
        text = body.decode("utf-8", "replace")
        try:
            payload = json.loads(text)
            return int(payload.get("Ret", 0)), str(payload.get("ErrMsg", ""))
        except (ValueError, TypeError):
            match = re.search(r"Ret\s*[:=]\s*(-?\d+)", text)
            ret = int(match.group(1)) if match else 0
            message = re.search(r'ErrMsg\s*[:=]\s*"([^"]*)"', text)
            return ret, message.group(1) if message else ""
        # (unreachable)

    def _session_with_cgid(self, cgid: str):
        session = self._session_factory()
        session.trust_env = False
        session.mount("https://", LegacyTLSAdapter())
        session.headers["User-Agent"] = "vpngui-captcha-labeler/1.0"
        host = self.gateway.split("://")[-1].split("/")[0].split(":")[0]
        session.cookies.set("cgid", cgid, domain=host, path="/")
        return session

    def verify_code(self, code: str, cgid: str | None = None) -> dict:
        """Check a CAPTCHA answer against the live gateway.

        Uses a throwaway account: the gateway validates the CAPTCHA before the
        credentials, so a *captcha* error (Ret=-40018 / 验证码输入错误) means the
        answer is wrong, while any other authentication error means the answer
        was accepted. Only valid for the most recently fetched image, because
        the session's cgid is bound to it.
        """
        session = self._session_with_cgid(cgid) if cgid else self._session
        if session is None:
            raise RuntimeError("no active VONE session; fetch an image first")
        gateway = self.gateway if "://" in self.gateway else "https://" + self.gateway
        session.post(gateway + "/vone/login/auth_param", timeout=15, verify=False)
        response = session.post(
            gateway + "/vone/login/user_pswd",
            data={
                "U": "captcha-verify",
                "P": "not-a-real-password",
                "Gid": code,
            },
            timeout=15,
            verify=False,
        )
        response.raise_for_status()
        ret, message = self._parse_login_response(response.content)
        captcha_error = ret == -40018 or "验证码" in message
        return {
            "accepted": not captcha_error,
            "ret": ret,
            "message": message,
            "captcha_error": captcha_error,
        }


#: Backwards-compatible name used by the aTrust tests/embedders.
Fetcher = AtrustFetcher


def make_fetcher(provider: str, *args, **kwargs) -> BaseFetcher:
    if provider.strip().lower() == "vone":
        return VoneFetcher(*args, **kwargs)
    return AtrustFetcher(*args, **kwargs)
