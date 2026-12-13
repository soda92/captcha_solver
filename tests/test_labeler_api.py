import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from clickcaptcha.labeler import compare_points, create_app, load_index, save_sample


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
        self.assertTrue(nxt["image"].startswith("data:image/jpeg;base64,"))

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

        with patch("clickcaptcha.labeler.evaluation._load_solver", return_value=fake_solve):
            first = self.client.post("/api/labeled/predict", json={"sha": sha}).get_json()
            second = self.client.post("/api/labeled/predict", json={"sha": sha}).get_json()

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

    def test_unknown_api_is_json_404_and_spa_falls_back(self):
        response = self.client.get("/api/nope")
        self.assertEqual(response.status_code, 404)
        self.assertIn("error", response.get_json())
        page = self.client.get("/some/spa/route")
        self.assertEqual(page.status_code, 200)
        self.assertIn(b"ok", page.data)


if __name__ == "__main__":
    unittest.main()
