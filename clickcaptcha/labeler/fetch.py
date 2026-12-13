"""Anonymous gateway fetching with pacing, session refresh and a daily cap."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path

import requests
import urllib3

from .config import image_suffix, load_fetch_state, save_fetch_state

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# The gateway's anonymous sid expires after a couple of minutes; refresh well
# before that and retry once if a request still comes back as "会话无效".
SESSION_TTL = 60.0
FAILURE_BACKOFF = 30.0


class Fetcher:
    """Fetch one CAPTCHA image on demand, with a cooldown and a daily cap.

    Only the anonymous authConfig + checkCode endpoints are used: no password
    is sent, so this cannot lock an account or count as a login attempt.
    """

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
        self._last = 0.0

    def retry_after(self) -> float:
        state = load_fetch_state(self.inbox)
        if self._last <= 0:
            self._last = float(state.get("last_unix", 0) or 0)
        remaining = self.interval - (time.time() - self._last)
        return max(0.0, remaining, self._backoff_until - time.time())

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

    def daily_allowed(self) -> bool:
        state = load_fetch_state(self.inbox)
        today = time.strftime("%Y-%m-%d")
        if state.get("date") != today:
            return True
        if self.max_per_day <= 0:
            return True
        return int(state.get("count", 0)) < self.max_per_day

    def fetch(self) -> Path | None:
        with self._lock:
            if self.retry_after() > 0 or not self.daily_allowed():
                return None
            self._ensure_session()
            data = self._check_code()
            suffix = image_suffix(data)
            if not suffix:
                # The sid can expire between the TTL check and this request.
                self.logf("gateway rejected the session; re-authenticating")
                self._ensure_session(force=True)
                data = self._check_code()
                suffix = image_suffix(data)
            if not suffix:
                self._backoff_until = time.time() + FAILURE_BACKOFF
                reason = self._session_error(data)
                snippet = data[:120].decode("utf-8", "replace").replace("\n", " ")
                raise RuntimeError(
                    f"gateway did not return an image: {reason or snippet}"
                )
            self._backoff_until = 0.0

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
            self.logf(f"fetched {name} ({len(data)} bytes, {state['count']} today)")
            return path


