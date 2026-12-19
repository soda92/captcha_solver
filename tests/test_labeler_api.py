import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from clickcaptcha.labeler import compare_points, create_app, load_index, save_sample
from clickcaptcha.labeler.store import update_boxes


class LabelerAPITest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.inbox = self.root / "inbox"
        self.samples = self.root / "samples"
        self.webui = self.root / "webui"
        self.inbox.mkdir()
        self.webui.mkdir()
        (self.webui / "index.html").write_text("<html>ok</html>", encoding="utf-8")
        self.image = self.inbox / "one.jpg"
        Image.new("RGB", (272, 192), "white").save(self.image, format="JPEG")
        self.app = create_app(
            inbox=self.inbox,
            sample_root=self.samples,
            provider="atrust",
            mode="click",
            webui=self.webui,
            fetcher=None,
            prefetch=4,
        )
        self.client = self.app.test_client()

    def tearDown(self):
        self.tmp.cleanup()

    def test_stats_next_save_list_image_delete(self):
        stats = self.client.get("/api/stats").get_json()
        self.assertEqual(stats["queue"], 1)
        self.assertEqual(stats["labeled_click"], 0)

        nxt = self.client.get("/api/next").get_json()
        self.assertEqual(nxt["name"], "one.jpg")
        self.assertEqual(len(nxt["image_sha256"]), 64)
        self.assertTrue(nxt["image"].startswith("data:image/jpeg;base64,"))
        named = self.client.get("/api/next", query_string={"name": "one.jpg"}).get_json()
        self.assertEqual(named["name"], "one.jpg")
        self.assertEqual(named["image_sha256"], nxt["image_sha256"])

        saved = self.client.post(
            "/api/save", json={"name": "one.jpg", "points": [[10, 20], [30, 40]]}
        ).get_json()
        self.assertNotEqual(saved["saved"], "duplicate")
        self.assertEqual(saved["remaining"], 0)

        entries = self.client.get("/api/labeled/list").get_json()["entries"]
        self.assertEqual(len(entries), 1)
        sha = entries[0]["image_sha256"]
        image = self.client.get(f"/api/labeled/image?sha={sha}")
        self.assertEqual(image.status_code, 200)
        self.assertEqual(image.mimetype, "image/jpeg")

        deleted = self.client.post("/api/labeled/delete", json={"sha": sha})
        self.assertEqual(deleted.status_code, 200)
        self.assertEqual(load_index(self.samples, "atrust"), [])

    def test_list_backfills_missing_dimensions_from_image(self):
        tall = self.root / "tall.jpg"
        Image.new("RGB", (272, 216), "white").save(tall, format="JPEG")
        save_sample(
            sample_root=self.samples,
            provider="atrust",
            image_path=tall,
            gateway="g",
            kind="click",
            points=[[10, 20], [30, 40]],
        )
        index = self.samples / "atrust" / "index.jsonl"
        entry = json.loads(index.read_text(encoding="utf-8").strip())
        entry.pop("width", None)
        entry.pop("height", None)
        index.write_text(json.dumps(entry) + "\n", encoding="utf-8")
        entries = self.client.get("/api/labeled/list").get_json()["entries"]
        self.assertEqual((entries[0]["width"], entries[0]["height"]), (272, 216))

        updated = update_boxes(
            self.samples,
            "atrust",
            entries[0]["image_sha256"],
            boxes=[{"role": "glyph", "box": [10, 10, 30, 30]}],
            points=[[10, 20], [30, 40]],
        )
        self.assertEqual((updated["width"], updated["height"]), (272, 216))

    def test_saved_suggestion_outcome_is_recomputed_after_point_edits(self):
        points = [[20, 20], [50, 20], [82, 28]]
        extra = {
            "suggestion_model": "atrust_yolo_smoke2.pt",
            "suggestion_points": [[20, 20], [50, 20], [65, 45]],
            "suggestion_boxes": [
                [10, 10, 30, 30],
                [40, 10, 60, 30],
                [49, 29, 80, 61],
            ],
            "suggestion_outcome": "accepted",
            "suggestion_point_outcomes": ["accepted", "accepted", "accepted"],
        }
        save_sample(
            sample_root=self.samples,
            provider="atrust",
            image_path=self.image,
            gateway="g",
            kind="click",
            points=points,
            extra=extra,
        )
        entries = self.client.get("/api/labeled/list").get_json()["entries"]
        self.assertEqual(entries[0]["suggestion_outcome"], "edited")
        self.assertEqual(
            entries[0]["suggestion_point_outcomes"],
            ["accepted", "accepted", "edited"],
        )
        stats = self.client.get("/api/stats").get_json()["model_accuracy"]
        self.assertEqual((stats["accepted"], stats["edited"]), (0, 1))
        self.assertEqual(stats["points"][2]["accepted"], 0)
        sha = entries[0]["image_sha256"]
        response = self.client.post(
            "/api/labeled/boxes",
            json={
                "sha": sha,
                "boxes": [{"role": "glyph", "box": [10, 10, 30, 30]}],
                "points": points,
            },
        )
        self.assertEqual(response.status_code, 200)
        stored = load_index(self.samples, "atrust")[0]
        self.assertEqual(stored["suggestion_outcome"], "edited")
        self.assertEqual(
            stored["suggestion_point_outcomes"],
            ["accepted", "accepted", "edited"],
        )

    def test_relabel_moves_back_to_queue(self):
        save_sample(
            sample_root=self.samples,
            provider="atrust",
            image_path=self.image,
            gateway="g",
            kind="click",
            points=[[1, 2]],
        )
        entries = self.client.get("/api/labeled/list").get_json()["entries"]
        sha = entries[0]["image_sha256"]
        response = self.client.post("/api/labeled/relabel", json={"sha": sha})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(list(self.inbox.glob("relabel-*"))), 1)
        self.assertEqual(load_index(self.samples, "atrust"), [])

    def test_predict_returns_errors_and_caches(self):
        save_sample(
            sample_root=self.samples,
            provider="atrust",
            image_path=self.image,
            gateway="g",
            kind="click",
            points=[[10, 20], [30, 40]],
        )
        entries = self.client.get("/api/labeled/list").get_json()["entries"]
        sha = entries[0]["image_sha256"]

        calls = []

        def fake_solve(_path):
            calls.append(1)
            return {
                "coordinates": [[12, 22], [80, 80]],
                "confidence": 0.55,
                "details": [{"score": 0.55}],
            }

        with patch(
            "clickcaptcha.labeler.evaluation._load_solver", return_value=fake_solve
        ):
            first = self.client.post(
                "/api/labeled/predict", json={"sha": sha}
            ).get_json()
            second = self.client.post(
                "/api/labeled/predict", json={"sha": sha}
            ).get_json()

        self.assertEqual(first["coordinates"], [[12, 22], [80, 80]])
        self.assertEqual(first["errors"], [2.8, 64.0])
        self.assertFalse(first["exact"])
        self.assertEqual(second, first)
        self.assertEqual(len(calls), 1, "prediction should be cached")

    def test_predict_rejects_unknown_sample(self):
        response = self.client.post("/api/labeled/predict", json={"sha": "nope"})
        self.assertEqual(response.status_code, 404)

    def test_compare_points(self):
        self.assertTrue(compare_points([[1, 1]], [[2, 2]], tolerance=2)["exact"])
        self.assertFalse(compare_points([[1, 1]], [[20, 20]])["exact"])
        self.assertEqual(compare_points([[1, 1]], [])["errors"], [])

    def test_live_verification_accepts_and_rejects(self):
        class FakeFetcher:
            last_image = "one.jpg"
            interval = 10
            max_per_day = 200

            def retry_after(self):
                return 0

            def daily_allowed(self):
                return True

            def verify_code(self, code, cgid=None):
                accepted = code == "CLpy"
                return {
                    "accepted": accepted,
                    "ret": 0 if accepted else -40018,
                    "message": "" if accepted else "验证码输入错误",
                    "captcha_error": not accepted,
                }

        app = create_app(
            inbox=self.inbox,
            sample_root=self.samples,
            provider="vone",
            mode="text",
            webui=self.webui,
            fetcher=FakeFetcher(),
            prefetch=4,
        )
        client = app.test_client()

        bad = client.post(
            "/api/text",
            json={"name": "one.jpg", "code": "AAAA", "verify": True},
        )
        self.assertEqual(bad.status_code, 400)
        self.assertIn("rejected", bad.get_json()["error"])
        self.assertEqual(bad.get_json()["code"], "captcha_rejected")
        self.assertEqual(load_index(self.samples, "vone"), [])

        good = client.post(
            "/api/text",
            json={"name": "one.jpg", "code": "CLpy", "verify": True},
        )
        self.assertEqual(good.status_code, 200)
        self.assertTrue(good.get_json()["verified"])
        entries = load_index(self.samples, "vone")
        self.assertEqual(len(entries), 1)
        self.assertTrue(entries[0]["verified"])

    def test_pause_stops_background_fetching(self):
        class CountingFetcher:
            interval = 10
            max_per_day = 200

            def __init__(self):
                self.calls = 0

            def retry_after(self):
                return 0

            def daily_allowed(self):
                return True

            def fetch(self):
                self.calls += 1
                return None

        fetcher = CountingFetcher()
        app = create_app(
            inbox=self.inbox,
            sample_root=self.samples,
            provider="atrust",
            mode="click",
            webui=self.webui,
            fetcher=fetcher,
            prefetch=4,
        )
        client = app.test_client()

        paused = client.post("/api/fetch", json={"paused": True}).get_json()
        self.assertTrue(paused["paused"])
        self.assertTrue(client.get("/api/stats").get_json()["paused"])
        self.assertTrue(client.get("/api/state").get_json()["paused"])

        nxt = client.get("/api/next").get_json()
        self.assertEqual(nxt["name"], "one.jpg")
        self.assertEqual(fetcher.calls, 0, "paused fetching must not call the gateway")

        client.post("/api/fetch", json={"paused": False})
        client.get("/api/next")
        self.assertEqual(fetcher.calls, 1)

    def test_correct_label_and_verified_guard(self):
        save_sample(
            sample_root=self.samples,
            provider="atrust",
            image_path=self.image,
            gateway="g",
            kind="text",
            code="AAAA",
        )
        sha = load_index(self.samples, "atrust")[0]["image_sha256"]
        response = self.client.post(
            "/api/labeled/correct", json={"sha": sha, "label": "ZZZZ"}
        )
        self.assertEqual(response.status_code, 200)
        corrected = load_index(self.samples, "atrust")[0]
        self.assertEqual(corrected["label"], "ZZZZ")
        self.assertTrue((self.samples / "atrust" / f"ZZZZ_{sha[:12]}.png").is_file())

        verified_image = self.inbox / "two.jpg"
        Image.new("RGB", (100, 30), "white").save(verified_image, format="JPEG")
        save_sample(
            sample_root=self.samples,
            provider="atrust",
            image_path=verified_image,
            gateway="g",
            kind="text",
            code="VVVV",
            verified=True,
        )
        verified = next(
            e for e in load_index(self.samples, "atrust") if e.get("verified")
        )
        blocked = self.client.post(
            "/api/labeled/correct",
            json={"sha": verified["image_sha256"], "label": "WWWW"},
        )
        self.assertEqual(blocked.status_code, 409)

    def test_predict_text_uses_model(self):
        save_sample(
            sample_root=self.samples,
            provider="atrust",
            image_path=self.image,
            gateway="g",
            kind="text",
            code="AAAA",
        )
        sha = load_index(self.samples, "atrust")[0]["image_sha256"]
        fake = {
            "text": "ABAA",
            "label": "AAAA",
            "exact": False,
            "distance": 1,
            "characters": 4,
        }
        with patch("clickcaptcha.labeler.web.predict_text_sample", return_value=fake):
            data = self.client.post(
                "/api/labeled/predict", json={"sha": sha}
            ).get_json()
        self.assertEqual(data["text"], "ABAA")
        self.assertEqual(data["distance"], 1)

    def test_text_save_records_model_suggestion(self):
        app = create_app(
            inbox=self.inbox,
            sample_root=self.samples,
            provider="vone",
            mode="text",
            webui=self.webui,
            fetcher=None,
            prefetch=4,
        )
        client = app.test_client()
        prediction = {
            "text": "AB12",
            "exact": True,
            "distance": 0,
            "confidence": -0.1,
            "margin": 1.0,
        }
        with patch(
            "clickcaptcha.labeler.web.predict_text_sample",
            return_value=prediction,
        ):
            response = client.post(
                "/api/text",
                json={"name": "one.jpg", "code": "AB12", "used_suggestion": True},
            )
        self.assertEqual(response.status_code, 200)
        entry = load_index(self.samples, "vone")[0]
        self.assertEqual(entry["suggestion"], "AB12")
        self.assertTrue(entry["suggestion_exact"])
        self.assertTrue(entry["assisted"])

    def test_history_reports_predictions(self):
        save_sample(
            sample_root=self.samples,
            provider="vone",
            image_path=self.image,
            gateway="g",
            kind="text",
            code="ABCD",
            extra={
                "suggestion": "ABCD",
                "suggestion_exact": True,
                "suggestion_distance": 0,
                "suggestion_confidence": -0.1,
                "suggestion_margin": 1.0,
                "assisted": True,
            },
        )
        second = self.inbox / "two.jpg"
        Image.new("RGB", (200, 60), "white").save(second, format="JPEG")
        save_sample(
            sample_root=self.samples,
            provider="vone",
            image_path=second,
            gateway="g",
            kind="text",
            code="AB12",
        )
        app = create_app(
            inbox=self.inbox,
            sample_root=self.samples,
            provider="vone",
            mode="text",
            webui=self.webui,
            fetcher=None,
            prefetch=4,
        )
        client = app.test_client()
        prediction = {
            "text": "AB12",
            "exact": True,
            "distance": 0,
            "confidence": -0.2,
            "margin": 0.5,
        }
        with patch(
            "clickcaptcha.labeler.web.predict_text_batch",
            return_value=[prediction, prediction],
        ):
            data = client.get("/api/history").get_json()
        self.assertEqual(data["total_text"], 2)
        self.assertEqual(data["scored"], 2)
        self.assertEqual(data["metrics"]["exact"], 1.0)
        self.assertEqual(data["metrics"]["unassisted_rows"], 1)
        self.assertEqual(data["metrics"]["unassisted_exact"], 1.0)

    def test_next_serves_queue_when_daily_cap_reached(self):
        class CapFetcher:
            interval = 10
            max_per_day = 100

            def retry_after(self):
                return 0

            def daily_allowed(self):
                return False

            def fetch(self):
                raise AssertionError("must not fetch when the cap is reached")

        app = create_app(
            inbox=self.inbox,
            sample_root=self.samples,
            provider="atrust",
            mode="click",
            webui=self.webui,
            fetcher=CapFetcher(),
            prefetch=4,
        )
        data = app.test_client().get("/api/next").get_json()
        self.assertEqual(data["name"], "one.jpg")
        self.assertNotIn("daily_cap", data)

    def test_next_serves_queue_when_fetch_fails(self):
        class BrokenFetcher:
            interval = 10
            max_per_day = 200

            def retry_after(self):
                return 0

            def daily_allowed(self):
                return True

            def fetch(self):
                raise RuntimeError("gateway down")

        app = create_app(
            inbox=self.inbox,
            sample_root=self.samples,
            provider="atrust",
            mode="click",
            webui=self.webui,
            fetcher=BrokenFetcher(),
            prefetch=4,
        )
        data = app.test_client().get("/api/next").get_json()
        self.assertEqual(data["name"], "one.jpg")

    def test_next_text_includes_model_suggestion(self):
        app = create_app(
            inbox=self.inbox,
            sample_root=self.samples,
            provider="vone",
            mode="text",
            webui=self.webui,
            fetcher=None,
            prefetch=4,
        )
        client = app.test_client()
        prediction = {
            "text": "AB12",
            "confidence": -0.1,
            "margin": 1.2,
            "exact": False,
            "distance": 4,
            "characters": 0,
        }
        with patch(
            "clickcaptcha.labeler.web.predict_text_sample",
            return_value=prediction,
        ):
            data = client.get("/api/next").get_json()
        self.assertEqual(data["name"], "one.jpg")
        self.assertEqual(data["suggestion"]["text"], "AB12")

    def test_multi_provider_site_scopes_requests(self):
        from clickcaptcha.labeler import LabelerContext, create_site

        vone_inbox = self.root / "vone-inbox"
        vone_inbox.mkdir()
        Image.new("RGB", (200, 60), "white").save(vone_inbox / "v.png")
        app = create_site(
            [
                LabelerContext(
                    provider="atrust",
                    mode="click",
                    inbox=self.inbox,
                    sample_root=self.samples,
                ),
                LabelerContext(
                    provider="vone",
                    mode="text",
                    inbox=vone_inbox,
                    sample_root=self.samples,
                ),
            ],
            self.webui,
        )
        client = app.test_client()

        state = client.get("/api/state").get_json()
        self.assertEqual(
            [item["provider"] for item in state["providers"]], ["atrust", "vone"]
        )
        self.assertEqual(state["provider"], "atrust")
        self.assertEqual(
            client.get("/api/state?provider=vone").get_json()["mode"], "text"
        )

        self.assertEqual(
            client.get("/api/next?provider=vone").get_json()["name"], "v.png"
        )
        self.assertEqual(
            client.get("/api/next?provider=atrust").get_json()["name"], "one.jpg"
        )

        saved = client.post(
            "/api/text?provider=vone", json={"name": "v.png", "code": "ABCD"}
        )
        self.assertEqual(saved.status_code, 200)
        self.assertEqual(
            len(client.get("/api/labeled/list?provider=vone").get_json()["entries"]), 1
        )
        self.assertEqual(
            len(client.get("/api/labeled/list?provider=atrust").get_json()["entries"]),
            0,
        )

        client.post("/api/fetch?provider=vone", json={"paused": True})
        self.assertTrue(client.get("/api/state?provider=vone").get_json()["paused"])
        self.assertFalse(client.get("/api/state?provider=atrust").get_json()["paused"])

    def test_expired_cgid_disables_gateway_verification(self):
        inbox = self.root / "expired-inbox"
        inbox.mkdir()
        image = inbox / "old.png"
        Image.new("RGB", (200, 60), "white").save(image)
        (inbox / "index.jsonl").write_text(
            json.dumps(
                {
                    "file": "old.png",
                    "gateway": "114.242.85.194:1443",
                    "cgid": "OLD",
                    "fetched_at": "2026-12-13T18:07:26+0800",
                }
            )
            + "\n",
            encoding="utf-8",
        )

        class FakeFetcher:
            last_image = ""
            interval = 10
            max_per_day = 200

            def __init__(self):
                self.verify_calls = 0

            def retry_after(self):
                return 0

            def daily_allowed(self):
                return True

            def verify_code(self, code, cgid=None):
                self.verify_calls += 1
                return {"accepted": True, "ret": 0, "message": "", "captcha_error": False}

        fetcher = FakeFetcher()
        app = create_app(
            inbox=inbox,
            sample_root=self.samples,
            provider="vone",
            mode="text",
            webui=self.webui,
            fetcher=fetcher,
            prefetch=4,
        )
        client = app.test_client()
        with patch(
            "clickcaptcha.labeler.web.predict_text_sample",
            return_value={
                "text": "4SOY",
                "confidence": -0.1,
                "margin": 1.2,
                "exact": False,
                "distance": 4,
                "characters": 0,
            },
        ):
            nxt = client.get("/api/next").get_json()
        self.assertFalse(nxt["verifiable"])
        self.assertTrue(nxt["verify_expired"])
        rejected = client.post(
            "/api/text",
            json={"name": "old.png", "code": "4SOY", "verify": True},
        )
        self.assertEqual(rejected.status_code, 409)
        self.assertIn("expired", rejected.get_json()["error"])
        self.assertEqual(fetcher.verify_calls, 0)

    def test_queue_view_lists_items_and_serves_images(self):
        inbox = self.root / "queue-inbox"
        inbox.mkdir()
        now = time.time()
        records = []
        for index, age in enumerate((30, 7200)):
            name = f"q{index}.png"
            image = inbox / name
            Image.new("RGB", (200, 60), "white").save(image)
            records.append(
                {
                    "file": name,
                    "cgid": f"CGID{index}",
                    "gateway": "114.242.85.194:1443",
                    "fetched_at": time.strftime(
                        "%Y-%m-%dT%H:%M:%S%z", time.localtime(now - age)
                    ),
                }
            )
        (inbox / "index.jsonl").write_text(
            "\n".join(json.dumps(row) for row in records) + "\n", encoding="utf-8"
        )

        class QueueFetcher:
            last_image = ""
            interval = 10
            max_per_day = 200

            def retry_after(self):
                return 0

            def daily_allowed(self):
                return True

            def verify_code(self, code, cgid=None):
                return {"accepted": True, "ret": 0, "message": "", "captcha_error": False}

        app = create_app(
            inbox=inbox,
            sample_root=self.samples,
            provider="vone",
            mode="text",
            webui=self.webui,
            fetcher=QueueFetcher(),
            prefetch=1,
        )
        client = app.test_client()
        with patch(
            "clickcaptcha.labeler.web.predict_text_sample",
            return_value={
                "text": "AB12",
                "confidence": -0.1,
                "margin": 1.2,
                "exact": False,
                "distance": 4,
                "characters": 0,
            },
        ):
            data = client.get("/api/queue").get_json()
        self.assertEqual([item["name"] for item in data["items"]], ["q0.png", "q1.png"])
        self.assertTrue(data["items"][0]["verifiable"])
        self.assertFalse(data["items"][0]["verify_expired"])
        self.assertGreater(data["items"][0]["verify_remaining_seconds"], 0)
        self.assertLessEqual(data["items"][0]["verify_remaining_seconds"], 120)
        self.assertEqual(data["items"][0]["suggestion"]["text"], "AB12")
        self.assertFalse(data["items"][1]["verifiable"])
        self.assertTrue(data["items"][1]["verify_expired"])
        self.assertEqual(data["items"][1]["verify_remaining_seconds"], 0)
        image = client.get("/api/inbox/image?name=q0.png")
        self.assertEqual(image.status_code, 200)
        self.assertEqual(image.mimetype, "image/png")
        self.assertEqual(client.get("/api/inbox/image?name=../x").status_code, 400)
        self.assertEqual(client.get("/api/inbox/image?name=missing.png").status_code, 404)

    def test_unknown_api_is_json_404_and_spa_falls_back(self):
        response = self.client.get("/api/nope")
        self.assertEqual(response.status_code, 404)
        self.assertIn("error", response.get_json())
        page = self.client.get("/some/spa/route")
        self.assertEqual(page.status_code, 200)
        self.assertIn(b"ok", page.data)


if __name__ == "__main__":
    unittest.main()


class LegacyKindAPITest(unittest.TestCase):
    def test_labeled_list_adds_default_kind_for_legacy_text_entries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inbox = root / "inbox"
            samples = root / "samples"
            webui = root / "webui"
            inbox.mkdir()
            webui.mkdir()
            (webui / "index.html").write_text("<html>ok</html>", encoding="utf-8")
            sample_dir = samples / "vone"
            sample_dir.mkdir(parents=True)
            image = sample_dir / "ABCD_0123456789ab.png"
            Image.new("RGB", (200, 60), "white").save(image, format="PNG")
            image_sha = __import__("hashlib").sha256(image.read_bytes()).hexdigest()
            (sample_dir / "index.jsonl").write_text(
                json.dumps(
                    {
                        "provider": "vone",
                        "label": "ABCD",
                        "image_sha256": image_sha,
                        "file": image.name,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            app = create_app(
                inbox=inbox,
                sample_root=samples,
                provider="vone",
                mode="text",
                webui=webui,
                fetcher=None,
                prefetch=4,
            )
            entries = app.test_client().get("/api/labeled/list").get_json()["entries"]
            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0]["kind"], "text")


class PausedStatePersistenceTest(unittest.TestCase):
    def test_fetch_paused_flag_survives_recreate_app(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inbox = root / "inbox"
            samples = root / "samples"
            webui = root / "webui"
            inbox.mkdir()
            webui.mkdir()
            (webui / "index.html").write_text("<html>ok</html>", encoding="utf-8")

            def make_app():
                return create_app(
                    inbox=inbox,
                    sample_root=samples,
                    provider="vone",
                    mode="text",
                    webui=webui,
                    fetcher=None,
                    prefetch=4,
                )

            client = make_app().test_client()
            response = client.post("/api/fetch", json={"paused": True})
            self.assertEqual(response.status_code, 200)
            self.assertTrue(response.get_json()["paused"])
            self.assertTrue((inbox / "paused.json").is_file())

            restarted = make_app().test_client()
            state = restarted.get("/api/state").get_json()
            self.assertTrue(state["paused"])
            stats = restarted.get("/api/stats").get_json()
            self.assertTrue(stats["paused"])

            response = restarted.post("/api/fetch", json={"paused": False})
            self.assertFalse(response.get_json()["paused"])
            self.assertFalse(
                make_app().test_client().get("/api/state").get_json()["paused"]
            )


class TrainAuxAPITest(unittest.TestCase):
    def test_train_comparisons_endpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inbox = root / "inbox"
            webui = root / "webui"
            inbox.mkdir()
            webui.mkdir()
            (webui / "index.html").write_text("<html>ok</html>", encoding="utf-8")
            app = create_app(
                inbox=inbox,
                sample_root=root / "samples",
                provider="vone",
                mode="text",
                webui=webui,
                fetcher=None,
                prefetch=4,
            )
            response = app.test_client().get("/api/train/comparisons")
            self.assertEqual(response.status_code, 200)
            payload = response.get_json()
            self.assertIn("comparisons", payload)
            self.assertIn("dataset", payload)
            models = app.test_client().get("/api/vone/models")
            self.assertEqual(models.status_code, 200)
            self.assertIn("models", models.get_json())


class TextGalleryAPITest(unittest.TestCase):
    def test_text_gallery_and_history_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inbox = root / "inbox"
            samples = root / "samples"
            webui = root / "webui"
            inbox.mkdir()
            webui.mkdir()
            (webui / "index.html").write_text("<html>ok</html>", encoding="utf-8")
            app = create_app(
                inbox=inbox,
                sample_root=samples,
                provider="vone",
                mode="text",
                webui=webui,
                fetcher=None,
                prefetch=4,
            )
            client = app.test_client()
            payload = client.get("/api/gallery/text").get_json()
            self.assertIn("entries", payload)
            self.assertIn("stats", payload)
            self.assertIn("total", payload["stats"])
            history = client.get("/api/history?limit=10").get_json()
            self.assertIn("mismatches", history["metrics"])
