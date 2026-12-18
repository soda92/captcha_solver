import json
import os
import tempfile

import requests
import time
import unittest
from pathlib import Path

from clickcaptcha.labeler import Fetcher

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
INVALID = json.dumps({"code": 75500002, "message": "会话无效"}).encode()


class FakeResponse:
    def __init__(self, content: bytes):
        self.content = content
        self.status_code = 200

    def raise_for_status(self):
        return None


class FakeSession:
    def __init__(self, checks):
        self.headers = {}
        self.checks = list(checks)
        self.auth_calls = 0
        self.check_calls = 0

    def get(self, url, **_kwargs):
        if url.endswith("/authConfig"):
            self.auth_calls += 1
            return FakeResponse(b"{}")
        self.check_calls += 1
        return FakeResponse(self.checks.pop(0))


class FetcherSessionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.inbox = Path(self.tmp.name) / "inbox"
        self.inbox.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def make(self, session):
        return Fetcher(
            gateway="https://example:4431",
            verify=False,
            inbox=self.inbox,
            interval=5,
            jitter=0,
            max_per_day=10,
            logf=lambda _message: None,
            session_factory=lambda: session,
        )

    def test_reauths_and_retries_when_session_expired(self):
        session = FakeSession([INVALID, PNG])
        fetcher = self.make(session)
        path = fetcher.fetch()
        self.assertIsNotNone(path)
        self.assertTrue(path.is_file())
        self.assertEqual(session.auth_calls, 2)
        self.assertEqual(session.check_calls, 2)

    def test_failure_sets_backoff_and_reports_gateway_error(self):
        session = FakeSession([INVALID, INVALID])
        fetcher = self.make(session)
        with self.assertRaises(RuntimeError) as context:
            fetcher.fetch()
        self.assertIn("会话无效", str(context.exception))
        self.assertGreater(fetcher.retry_after(), 0)

    def test_refreshes_session_by_age(self):
        session = FakeSession([PNG, PNG])
        fetcher = self.make(session)
        self.assertIsNotNone(fetcher.fetch())
        self.assertEqual(session.auth_calls, 1)
        fetcher._session_at = time.time() - 120
        fetcher._last = time.time() - 10
        self.assertIsNotNone(fetcher.fetch())
        self.assertEqual(session.auth_calls, 2)

    def test_daily_cap_persists(self):
        session = FakeSession([PNG])
        fetcher = self.make(session)
        fetcher.max_per_day = 1
        self.assertIsNotNone(fetcher.fetch())
        fetcher._last = time.time() - 10
        self.assertIsNone(fetcher.fetch())
        self.assertFalse(fetcher.daily_allowed())


if __name__ == "__main__":
    unittest.main()


class FakeVoneSession:
    def __init__(self, images, login_response=None):
        self.images = list(images)
        self.login_response = login_response or b'{"Ret":-40010,"ErrMsg":"bad user"}'
        self.headers = {}
        self.trust_env = True
        self.cookies = requests.cookies.RequestsCookieJar()
        self.cookies.set("cgid", "TESTCGID", domain="114.242.85.194", path="/")

    def mount(self, *_args, **_kwargs):
        return None

    def get(self, url, **_kwargs):
        if not self.images:
            return FakeResponse(b'{"error":"no image"}')
        return FakeResponse(self.images.pop(0))

    def post(self, url, **_kwargs):
        if url.endswith("/vone/login/auth_param"):
            return FakeResponse(b'gid:"on"')
        return FakeResponse(self.login_response)


class VoneFetcherTest(unittest.TestCase):
    def test_fetches_png_without_credentials(self):
        from clickcaptcha.labeler.fetch import VoneFetcher

        with tempfile.TemporaryDirectory() as tmp:
            inbox = Path(tmp)
            session = FakeVoneSession([PNG])
            fetcher = VoneFetcher(
                gateway="114.242.85.194:1443",
                verify=False,
                inbox=inbox,
                interval=5,
                jitter=0,
                max_per_day=10,
                logf=lambda _message: None,
                session_factory=lambda: session,
            )
            path = fetcher.fetch()
            self.assertIsNotNone(path)
            self.assertTrue(path.is_file())
            self.assertFalse(session.trust_env)
            self.assertEqual(len(list(inbox.glob("*.png"))), 1)
            record = json.loads((inbox / "index.jsonl").read_text().splitlines()[-1])
            self.assertEqual(record["cgid"], "TESTCGID")


class VerifyExpiryTest(unittest.TestCase):
    def test_verify_record_expired_uses_fetched_at_and_mtime(self):
        from clickcaptcha.labeler.fetch import verify_record_expired

        now = 1_800_000_000.0
        fresh = {"fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(now - 60))}
        old = {"fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(now - 3600))}
        self.assertFalse(verify_record_expired(fresh, now=now, ttl=600))
        self.assertTrue(verify_record_expired(old, now=now, ttl=600))
        self.assertTrue(verify_record_expired({}, now=now))
        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp) / "x.png"
            image.write_bytes(PNG)
            os.utime(image, (now - 3600, now - 3600))
            self.assertTrue(verify_record_expired({}, image, now=now, ttl=600))
            os.utime(image, (now - 30, now - 30))
            self.assertFalse(verify_record_expired({}, image, now=now, ttl=600))


class VoneVerificationTest(unittest.TestCase):
    def fetcher_with(self, login_response):
        from clickcaptcha.labeler.fetch import VoneFetcher

        with tempfile.TemporaryDirectory() as tmp:
            session = FakeVoneSession([PNG], login_response=login_response)
            fetcher = VoneFetcher(
                gateway="114.242.85.194:1443",
                verify=False,
                inbox=Path(tmp),
                interval=5,
                jitter=0,
                max_per_day=10,
                logf=lambda _message: None,
                session_factory=lambda: session,
            )
            fetcher.fetch()
            return fetcher, session

    def test_wrong_captcha_is_rejected(self):
        fetcher, session = self.fetcher_with(
            '{"ErrMsg":"验证码输入错误/Verification code input error","user_err_num":"0","Ret":-40018}'
        )
        result = fetcher.verify_code("AAAA")
        self.assertFalse(result["accepted"])
        self.assertTrue(result["captcha_error"])

    def test_non_captcha_error_means_captcha_accepted(self):
        fetcher, session = self.fetcher_with(
            '{"ErrMsg":"user not found","user_err_num":"1","Ret":-40010}'
        )
        result = fetcher.verify_code("1aV4")
        self.assertTrue(result["accepted"])
        self.assertFalse(result["captcha_error"])


class FailingVoneSession:
    def __init__(self):
        self.headers = {}
        self.trust_env = True
        self.calls = 0

    def mount(self, *_args, **_kwargs):
        return None

    def get(self, *_args, **_kwargs):
        self.calls += 1
        raise requests.exceptions.ConnectionError("remote closed")


class VoneBackoffTest(unittest.TestCase):
    def test_failures_back_off_exponentially_and_reset_session(self):
        import requests

        from clickcaptcha.labeler.fetch import VoneFetcher

        with tempfile.TemporaryDirectory() as tmp:
            session = FailingVoneSession()
            fetcher = VoneFetcher(
                gateway="114.242.85.194:1443",
                verify=False,
                inbox=Path(tmp),
                interval=5,
                jitter=0,
                max_per_day=10,
                logf=lambda _message: None,
                session_factory=lambda: session,
            )
            with self.assertRaises(requests.exceptions.ConnectionError):
                fetcher.fetch()
            self.assertEqual(fetcher._failures, 1)
            first = fetcher.retry_after()
            self.assertIsNone(fetcher._session)
            fetcher._backoff_until = 0  # 模拟已经等待超过退避时间
            with self.assertRaises(requests.exceptions.ConnectionError):
                fetcher.fetch()
            self.assertEqual(fetcher._failures, 2)
            self.assertGreater(fetcher.retry_after(), first)
