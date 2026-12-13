import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from clickcaptcha.labeler.evaluation import run_evaluation


class RunEvaluationTest(unittest.TestCase):
    def test_invokes_the_clickcaptcha_module(self):
        with patch(
            "clickcaptcha.labeler.evaluation.export_click_dataset", return_value=1
        ), patch("clickcaptcha.labeler.evaluation.subprocess.run") as run:
            run.return_value = MagicMock(returncode=0, stdout="ok\n", stderr="")
            output = run_evaluation(Path("/tmp"), "atrust")
        self.assertEqual(output, "ok")
        argv = run.call_args[0][0]
        self.assertEqual(argv[1:3], ["-m", "clickcaptcha.evaluate"])


if __name__ == "__main__":
    unittest.main()
