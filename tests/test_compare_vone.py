import importlib.util
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from clickcaptcha.trainer import compare_vone

TORCH = importlib.util.find_spec("torch") is not None


class CompareVoneTest(unittest.TestCase):
    def test_dry_run_builds_commands_for_both_arches(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            buffer = StringIO()
            with redirect_stdout(buffer):
                code = compare_vone.main(
                    [
                        "--dry-run",
                        "--arches",
                        "crnn,bilstm",
                        "--seeds",
                        "0,1",
                        "--epochs",
                        "3",
                        "--verified-only",
                        "--no-init",
                        "--out-dir",
                        str(out_dir),
                    ]
                )
            self.assertEqual(code, 0)
            output = buffer.getvalue()
            payload = json.loads(output[output.index("[") :])
            self.assertEqual(len(payload), 4)
            outs = {Path(item["out"]).name for item in payload}
            self.assertEqual(
                outs,
                {
                    "vone_crnn_seed0.pth",
                    "vone_bilstm_seed0.pth",
                    "vone_crnn_seed1.pth",
                    "vone_bilstm_seed1.pth",
                },
            )
            for item in payload:
                command = item["command"]
                self.assertIn("--arch", command)
                self.assertIn(item["arch"], command)
                self.assertIn("--no-keep-best", command)
                self.assertIn("--case-insensitive", command)
                self.assertIn("--verified-only", command)
                self.assertNotIn("--init", command)

    def test_dry_run_supports_split_init_grid_and_new_options(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            buffer = StringIO()
            with redirect_stdout(buffer):
                code = compare_vone.main(
                    [
                        "--dry-run",
                        "--arches",
                        "crnn_conv",
                        "--seeds",
                        "0",
                        "--split-seeds",
                        "0",
                        "--init-seeds",
                        "0,1",
                        "--epochs",
                        "3",
                        "--lr",
                        "0.0003",
                        "--warmup-epochs",
                        "5",
                        "--dropout",
                        "0.1",
                        "--augment",
                        "--no-init",
                        "--out-dir",
                        str(out_dir),
                    ]
                )
            self.assertEqual(code, 0)
            output = buffer.getvalue()
            payload = json.loads(output[output.index("[") :])
            self.assertEqual(len(payload), 2)
            outs = {Path(item["out"]).name for item in payload}
            self.assertEqual(
                outs,
                {
                    "vone_crnn_conv_seed0.pth",
                    "vone_crnn_conv_split0_init1.pth",
                },
            )
            for item in payload:
                command = item["command"]
                self.assertIn("crnn_conv", command)
                self.assertIn("0.0003", command)
                self.assertIn("--warmup-epochs", command)
                self.assertIn("--dropout", command)
                self.assertIn("--augment", command)
                self.assertIn("--split-seed", command)
                self.assertIn("--init-seed", command)

    @unittest.skipUnless(TORCH, "torch not installed")
    def test_crnn_accepts_native_vone_shape(self):
        import torch
        from solver.ml_solver import CRNN

        model = CRNN(37)
        output = model(torch.rand(2, 1, 60, 200))
        self.assertEqual(tuple(output.shape), (50, 2, 37))

    @unittest.skipUnless(TORCH, "torch not installed")
    def test_crnn_conv_accepts_native_vone_shape(self):
        import torch
        from solver.ml_solver import CRNNConv

        model = CRNNConv(37, dropout=0.1)
        output = model(torch.rand(2, 1, 60, 200))
        self.assertEqual(tuple(output.shape), (50, 2, 37))
        self.assertEqual(sum(p.numel() for p in model.parameters()), 465637)

    @unittest.skipUnless(TORCH, "torch not installed")
    def test_gru_accepts_native_vone_shape(self):
        import torch
        from solver.ml_solver import CRNNGru

        model = CRNNGru(37)
        output = model(torch.rand(2, 1, 60, 200))
        self.assertEqual(tuple(output.shape), (50, 2, 37))


if __name__ == "__main__":
    unittest.main()
