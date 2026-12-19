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
