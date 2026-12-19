import sys
import tempfile
import unittest
from pathlib import Path

from clickcaptcha.measure_vone import predict_with_command


class MeasureVoneSolverCommandTest(unittest.TestCase):
    def test_json_and_plain_solver_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp) / "captcha.png"
            image.write_bytes(b"png")
            script = (
                "import json,sys; sys.stdin.buffer.read(); "
                "print(json.dumps({'text':'ab12','confidence':0.9}))"
            )
            result = predict_with_command(
                f"{sys.executable} -c \"{script}\"", image
            )
            self.assertEqual(result["text"], "ab12")
            self.assertAlmostEqual(result["confidence"], -0.105, places=2)
            plain = predict_with_command(
                f"{sys.executable} -c \"import sys; sys.stdin.buffer.read(); print('cd34')\"",
                image,
            )
            self.assertEqual(plain["text"], "cd34")
            self.assertIsNone(plain["confidence"])

    def test_solver_failure_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp) / "captcha.png"
            image.write_bytes(b"png")
            with self.assertRaises(RuntimeError):
                predict_with_command(
                    f"{sys.executable} -c \"import sys; sys.exit(1)\"", image
                )


if __name__ == "__main__":
    unittest.main()


class MeasureVoneSaveRejectedTest(unittest.TestCase):
    def test_save_rejected_to_inbox_copies_image_and_metadata(self):
        import json
        from clickcaptcha.measure_vone import save_rejected_to_inbox

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = root / "miss.png"
            image.write_bytes(b"png-bytes")
            inbox = root / "inbox"
            saved = save_rejected_to_inbox(
                image,
                inbox,
                {"sha256": "abc", "gateway": "https://gw:1443", "fetched_at": "now"},
                "https://gw:1443",
                {"text": "WRONG", "confidence": -1.2},
            )
            self.assertTrue(saved)
            self.assertEqual((inbox / "miss.png").read_bytes(), b"png-bytes")
            records = [
                json.loads(line)
                for line in (inbox / "index.jsonl").read_text().splitlines()
            ]
            self.assertEqual(records[0]["source"], "live-measure-miss")
            self.assertEqual(records[0]["predicted_code"], "WRONG")
            self.assertEqual(records[0]["sha256"], "abc")
            self.assertFalse(
                save_rejected_to_inbox(
                    image,
                    inbox,
                    {},
                    "https://gw:1443",
                    {"text": "WRONG"},
                )
            )
