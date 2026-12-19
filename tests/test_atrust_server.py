import importlib.util
import unittest

from clickcaptcha.atrust_server import (
    MAX_IMAGE_BYTES,
    check_confidence,
    create_app,
    main,
)

FLASK = importlib.util.find_spec("flask") is not None


@unittest.skipUnless(FLASK, "flask not installed")
class AtrustServerTest(unittest.TestCase):
    def setUp(self):
        self.calls = []

        def solver(payload):
            self.calls.append(payload)
            return {
                "coordinates": [[10, 20], [30, 40], [50, 60]],
                "confidence": 0.75,
                "model": "detector+embedder",
            }

        self.app = create_app(
            solver,
            {"model": "detector+embedder", "detector": "detector"},
        )
        self.client = self.app.test_client()

    def test_health_reports_loaded_model(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["status"], "ok")
        self.assertEqual(response.get_json()["detector"], "detector")

    def test_solve_accepts_raw_image_bytes(self):
        response = self.client.post("/solve", data=b"png-bytes")
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(
            payload["coordinates"], [[10, 20], [30, 40], [50, 60]]
        )
        self.assertEqual(payload["confidence"], 0.75)
        self.assertEqual(payload["model"], "detector+embedder")
        self.assertEqual(self.calls, [b"png-bytes"])

    def test_empty_image_is_rejected_without_solving(self):
        response = self.client.post("/solve", data=b"")
        self.assertEqual(response.status_code, 400)
        self.assertEqual(self.calls, [])

    def test_unsolvable_image_returns_no_coordinates(self):
        def solver(_payload):
            raise ValueError("expected 3 caption glyphs, got 0")

        app = create_app(solver)
        response = app.test_client().post("/solve", data=b"png")
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.get_json()["error"], "captcha_not_solvable")
        self.assertNotIn("coordinates", response.get_json())

    def test_oversized_image_is_rejected(self):
        response = self.client.post("/solve", data=b"x" * (MAX_IMAGE_BYTES + 1))
        self.assertEqual(response.status_code, 413)
        self.assertEqual(response.get_json()["error"], "image_too_large")
        self.assertEqual(self.calls, [])

    def test_confidence_and_margin_gates(self):
        result = {
            "confidence": 0.58,
            "point_assignment_margins": [0.12, 0.05, 0.08],
        }
        check_confidence(result)
        check_confidence(result, min_confidence=0.55)
        check_confidence(result, min_assignment_margin=0.04)
        with self.assertRaises(ValueError):
            check_confidence(result, min_confidence=0.60)
        with self.assertRaises(ValueError):
            check_confidence(result, min_assignment_margin=0.06)
        with self.assertRaises(ValueError):
            check_confidence(
                {"confidence": 0.9, "point_assignment_margins": []},
                min_assignment_margin=0.01,
            )

    def test_non_loopback_host_is_refused(self):
        with self.assertRaises(SystemExit):
            main(["--host", "0.0.0.0"])


if __name__ == "__main__":
    unittest.main()
