import json
import tempfile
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
    def __init__(self, images):
        self.images = list(images)
        self.headers = {}
        self.trust_env = True

    def mount(self, *_args, **_kwargs):
        return None

    def get(self, url, **_kwargs):
        if not self.images:
            return FakeResponse(b'{"error":"no image"}')
        return FakeResponse(self.images.pop(0))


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
