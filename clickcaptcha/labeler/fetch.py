"""带请求间隔控制、会话刷新和每日上限的匿名网关抓取。"""

from __future__ import annotations

import hashlib
import json
import os
import re
import ssl
import threading
import time
from datetime import datetime
from pathlib import Path

import requests
import requests.adapters
import urllib3

from .config import image_suffix, load_fetch_state, save_fetch_state

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# 网关的匿名 sid 会在几分钟后过期；提前刷新，并且如果请求仍返回
# "会话无效"，则重试一次。
SESSION_TTL = 60.0
FAILURE_BACKOFF = 30.0
#: VONE 的 cgid 只对不久前抓取的图片有效；超过这个时间就禁用网关校验，
#: 避免把“旧挑战已过期”误报成“验证码输入错误”。
VERIFY_TTL_SECONDS = 2 * 60.0


def record_age_seconds(
    record: dict,
    image_path: Path | None = None,
    *,
    now: float | None = None,
) -> float | None:
    """抓取时间距今多少秒；无法确定时间时返回 None。"""
    raw = str((record or {}).get("fetched_at") or "").strip()
    timestamp: float | None = None
    if raw:
        try:
            timestamp = datetime.strptime(raw, "%Y-%m-%dT%H:%M:%S%z").timestamp()
        except ValueError:
            timestamp = None
    if timestamp is None and image_path is not None:
        try:
            timestamp = image_path.stat().st_mtime
        except OSError:
            timestamp = None
    if timestamp is None:
        return None
    return max(0.0, (now if now is not None else time.time()) - timestamp)


def verify_record_expired(
    record: dict,
    image_path: Path | None = None,
    *,
    ttl: float = VERIFY_TTL_SECONDS,
    now: float | None = None,
) -> bool:
    """判断抓取记录是否已经超出网关校验窗口。

    优先使用 index.jsonl 里的 ``fetched_at``；旧记录缺少时间戳时退回图片
    文件 mtime。完全没有时间信息时按已过期处理。
    """
    age = record_age_seconds(record, image_path, now=now)
    if age is None:
        return True
    return age > ttl


class BaseFetcher:
    """共用的请求间隔控制、每日上限和持久化逻辑；子类负责抓取字节数据。"""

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
        """供子类重写的钩子；在重新抛出异常之前调用。"""

    def _metadata(self) -> dict:
        """抓取图像的额外索引字段（例如绑定的 cgid）。"""
        return {}

    def fetch(self) -> Path | None:
        with self._lock:
            if self.retry_after() > 0 or not self.daily_allowed():
                return None
            try:
                data = self._fetch_image()
            except Exception:
                self._failures += 1
                delay = min(FAILURE_BACKOFF * (2 ** (self._failures - 1)), 300.0)
                self._backoff_until = time.time() + delay
                self.logf(f"fetch failed ({self._failures}x); backing off {delay:.0f}s")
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
    """通过匿名 authConfig + checkCode 接口抓取 aTrust 图形/校验验证码。"""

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
        if (
            force
            or self._session is None
            or time.time() - self._session_at > SESSION_TTL
        ):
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
    """VONE 网关仍使用弱加密套件协商 TLS 1.0。"""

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
    """TopSec VONE 文本验证码：匿名访问 /vone/login/gid，返回 200x60 PNG。"""

    def _open_session(self) -> None:
        session = self._session_factory()
        session.trust_env = False  # 旧版网关可直连访问
        session.mount("https://", LegacyTLSAdapter())
        session.headers["User-Agent"] = "vpngui-captcha-labeler/1.0"
        self._session = session
        self._session_at = time.time()

    def _on_fetch_failure(self) -> None:
        # 连接中断通常意味着网关正在限流，或者 TLS 会话已经失效；
        # 下次重新建立新会话。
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
    def _parse_login_response(body: bytes | str) -> tuple[int, str]:
        text = (
            body.decode("utf-8", "replace")
            if isinstance(body, (bytes, bytearray))
            else str(body)
        )
        try:
            payload = json.loads(text)
            return int(payload.get("Ret", 0)), str(payload.get("ErrMsg", ""))
        except (ValueError, TypeError):
            match = re.search(r"Ret\s*[:=]\s*(-?\d+)", text)
            ret = int(match.group(1)) if match else 0
            message = re.search(r'ErrMsg\s*[:=]\s*"([^"]*)"', text)
            return ret, message.group(1) if message else ""
        # （不可达）

    def _session_with_cgid(self, cgid: str):
        session = self._session_factory()
        session.trust_env = False
        session.mount("https://", LegacyTLSAdapter())
        session.headers["User-Agent"] = "vpngui-captcha-labeler/1.0"
        host = self.gateway.split("://")[-1].split("/")[0].split(":")[0]
        session.cookies.set("cgid", cgid, domain=host, path="/")
        return session

    def verify_code(self, code: str, cgid: str | None = None) -> dict:
        """向真实网关校验验证码答案。

        使用一次性账号：网关会先校验验证码再校验凭据，因此 *captcha* 错误
        （Ret=-40018 / 验证码输入错误）表示答案错误，而其他任何认证错误都表示
        答案被接受。该结果仅对最近抓取的图像有效，因为会话的 cgid 与它绑定。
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


#: 向后兼容的名称，供 aTrust 测试/嵌入器使用。
Fetcher = AtrustFetcher


def make_fetcher(provider: str, *args, **kwargs) -> BaseFetcher:
    if provider.strip().lower() == "vone":
        return VoneFetcher(*args, **kwargs)
    return AtrustFetcher(*args, **kwargs)
