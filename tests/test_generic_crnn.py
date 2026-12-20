import hashlib
import importlib.util
import json
import struct
import tempfile
import unittest
from pathlib import Path

TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(TORCH, "torch not installed (requirements-train.txt)")
class GenericCRNNTrainerTest(unittest.TestCase):
    def test_profile_validation_and_preprocess(self):
        from trainer.generic_crnn import Profile, preprocess_rgb

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "profile.json"
            path.write_text(
                json.dumps({"charset": "ba", "label_length": 2}), encoding="utf-8"
            )
            profile = Profile.load(path)
            self.assertEqual(profile.classes, "-ab")
            self.assertEqual(profile.image_width, 100)
            self.assertEqual(profile.image_height, 32)

            path.write_text(
                json.dumps({"charset": "ab", "label_length": 2, "image_height": 31}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                Profile.load(path)

            path.write_text(
                json.dumps(
                    {
                        "charset": "ab",
                        "label_length": 2,
                        "arch": "crnn_conv",
                        "image_height": 48,
                    }
                ),
                encoding="utf-8",
            )
            tall = Profile.load(path)
            self.assertEqual(tall.arch, "crnn_conv")
            self.assertEqual(tall.image_height, 48)

            import numpy as np

            rgb = np.full((50, 100, 3), 255, dtype=np.uint8)
            rgb[0, 0] = (0, 0, 0)
            canvas = preprocess_rgb(rgb, profile)
            self.assertEqual(canvas.shape, (32, 100))
            self.assertEqual(canvas[0, 0], 255)  # 左侧留白
            self.assertEqual(
                canvas[0, 18], 0
            )  # 缩小到 64x32 后居中，左上角黑点落在 x=18
            tall_canvas = preprocess_rgb(rgb, tall)
            self.assertEqual(tall_canvas.shape, (48, 100))
            self.assertEqual(tall_canvas[0, 2], 0)  # 96x48 居中，x=2

    def test_cli_exports_bundle_and_parity(self):
        from PIL import Image, ImageDraw

        from trainer.generic_crnn import run

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data = root / "labeled"
            data.mkdir()
            labels = ["ab", "ba", "aa", "bb", "ab", "ba"]
            for index, label in enumerate(labels):
                image = Image.new("RGB", (100, 50), "white")
                draw = ImageDraw.Draw(image)
                draw.rectangle(
                    (12 + index * 3, 10, 46 + index * 3, 40), fill=(25, 35, 160)
                )
                image.save(data / f"{label}_{index:02x}.png")

            profile_path = root / "profile.json"
            profile_path.write_text(
                json.dumps(
                    {
                        "charset": "ab",
                        "label_length": 2,
                        "image_width": 100,
                        "image_height": 32,
                        "export_magic": "TEST1\u0000\u0000\u0000",
                    }
                ),
                encoding="utf-8",
            )
            out_path = root / "model.bin"
            parity_dir = root / "parity"
            metrics_path = root / "metrics.json"
            exclude_path = root / "exclude.txt"
            exclude_path.write_text("00\n", encoding="utf-8")
            rc = run(
                [
                    "--profile",
                    str(profile_path),
                    "--data",
                    str(data),
                    "--export",
                    str(out_path),
                    "--parity-dir",
                    str(parity_dir),
                    "--checkpoint",
                    str(root / "best.pt"),
                    "--metrics",
                    str(metrics_path),
                    "--exclude-hashes",
                    str(exclude_path),
                    "--epochs",
                    "1",
                    "--patience",
                    "2",
                    "--batch-size",
                    "2",
                    "--threads",
                    "1",
                ]
            )
            self.assertEqual(rc, 0)

            blob = out_path.read_bytes()
            self.assertEqual(blob[:8], b"TEST1\x00\x00\x00")
            classes_len, width, height, num_floats = struct.unpack("<IIII", blob[8:24])
            self.assertEqual((classes_len, width, height), (3, 100, 32))
            self.assertEqual(blob[24 : 24 + classes_len], b"-ab")
            expected_floats = sum(
                out_c * in_c * 9 + out_c
                for in_c, out_c in ((1, 32), (32, 64), (64, 128), (128, 256))
            )
            expected_floats += 3 * 256 + 3
            self.assertEqual(num_floats, expected_floats)
            self.assertEqual(len(blob), 24 + classes_len + num_floats * 4)

            parity = json.loads(
                (parity_dir / "parity.json").read_text(encoding="utf-8")
            )
            self.assertEqual(parity["classes"], "-ab")
            self.assertEqual(parity["image_width"], 100)
            self.assertEqual(parity["image_height"], 32)
            self.assertTrue(parity["cases"])
            first = parity["cases"][0]
            self.assertTrue((parity_dir / first["image"]).is_file())
            self.assertEqual(len(first["logits"]), 25)
            self.assertEqual(len(first["logits"][0]), 3)

            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            self.assertEqual(metrics["label_count"], 5)
            self.assertEqual(sum(metrics["splits"].values()), 5)
            self.assertLess(metrics["test"]["n"], 2)
            self.assertEqual(len(metrics["dataset_sha256"]), 64)
            self.assertEqual(metrics["export_sha256"], hashlib.sha256(blob).hexdigest())
            self.assertEqual(metrics["test"]["n"], 1)

    def test_cli_exports_conv_head_at_48px(self):
        from PIL import Image, ImageDraw

        from trainer.generic_crnn import run

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data = root / "labeled"
            data.mkdir()
            labels = ["ab", "ba", "aa", "bb", "ab", "ba"]
            for index, label in enumerate(labels):
                image = Image.new("RGB", (100, 50), "white")
                draw = ImageDraw.Draw(image)
                draw.rectangle(
                    (12 + index * 3, 10, 46 + index * 3, 40), fill=(25, 35, 160)
                )
                image.save(data / f"{label}_{index:02x}.png")

            profile_path = root / "profile.json"
            profile_path.write_text(
                json.dumps(
                    {
                        "charset": "ab",
                        "label_length": 2,
                        "arch": "crnn_conv",
                        "dropout": 0.1,
                        "image_width": 100,
                        "image_height": 48,
                        "export_magic": "TEST2\u0000\u0000\u0000",
                    }
                ),
                encoding="utf-8",
            )
            out_path = root / "model.bin"
            parity_dir = root / "parity"
            metrics_path = root / "metrics.json"
            rc = run(
                [
                    "--profile",
                    str(profile_path),
                    "--data",
                    str(data),
                    "--export",
                    str(out_path),
                    "--parity-dir",
                    str(parity_dir),
                    "--checkpoint",
                    str(root / "best.pt"),
                    "--metrics",
                    str(metrics_path),
                    "--epochs",
                    "1",
                    "--patience",
                    "2",
                    "--batch-size",
                    "2",
                    "--threads",
                    "1",
                ]
            )
            self.assertEqual(rc, 0)

            blob = out_path.read_bytes()
            self.assertEqual(blob[:8], b"TEST2\x00\x00\x00")
            classes_len, width, height, num_floats = struct.unpack("<IIII", blob[8:24])
            self.assertEqual((classes_len, width, height), (3, 100, 48))
            expected_floats = sum(
                out_c * in_c * 9 + out_c
                for in_c, out_c in ((1, 32), (32, 64), (64, 128), (128, 256))
            )
            expected_floats += 256 * 2 + 256 * 3 + 256 + 256 * 256 + 256
            expected_floats += 3 * 256 + 3
            self.assertEqual(num_floats, expected_floats)
            self.assertEqual(len(blob), 24 + classes_len + num_floats * 4)

            parity = json.loads(
                (parity_dir / "parity.json").read_text(encoding="utf-8")
            )
            self.assertEqual(parity["arch"], "crnn_conv")
            self.assertEqual(parity["image_height"], 48)
            self.assertEqual(len(parity["cases"][0]["logits"]), 25)
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            self.assertEqual(metrics["arch"], "crnn_conv")
            self.assertEqual(metrics["image_height"], 48)
            self.assertEqual(metrics["dropout"], 0.1)

    def test_fixed_length_beam_recovers_extra_character(self):
        import torch
        from trainer.generic_crnn import decode_fixed_length

        classes = "-abcde"
        logits = torch.full((8, 1, len(classes)), -20.0)
        # Unconstrained path emits 5 letters ("abcde"); constrained path must
        # return exactly four letters with positive CTC probability mass.
        frames = [0, 1, 2, 3, 4, 5, 0, 0]
        for t, k in enumerate(frames):
            logits[t, 0, k] = 0.0
        log_probs = torch.log_softmax(logits, dim=2)
        greedy = decode_fixed_length(log_probs, classes, 5)[0][0]
        self.assertEqual(greedy, "abcde")
        fixed, confidence = decode_fixed_length(log_probs, classes, 4)[0]
        self.assertEqual(len(fixed), 4)
        self.assertGreater(confidence, 0.0)

    def test_cli_exports_two_block_conv_head(self):
        from PIL import Image, ImageDraw

        from trainer.generic_crnn import run

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data = root / "labeled"
            data.mkdir()
            labels = ["ab", "ba", "aa", "bb", "ab", "ba"]
            for index, label in enumerate(labels):
                image = Image.new("RGB", (100, 50), "white")
                draw = ImageDraw.Draw(image)
                draw.rectangle(
                    (12 + index * 3, 10, 46 + index * 3, 40), fill=(25, 35, 160)
                )
                image.save(data / f"{label}_{index:02x}.png")
            profile_path = root / "profile.json"
            profile_path.write_text(
                json.dumps(
                    {
                        "charset": "ab",
                        "label_length": 2,
                        "arch": "crnn_conv2",
                        "dropout": 0.1,
                        "image_width": 100,
                        "image_height": 48,
                        "export_magic": "TEST3\u0000\u0000\u0000",
                    }
                ),
                encoding="utf-8",
            )
            out_path = root / "model.bin"
            parity_dir = root / "parity"
            metrics_path = root / "metrics.json"
            rc = run(
                [
                    "--profile", str(profile_path),
                    "--data", str(data),
                    "--export", str(out_path),
                    "--parity-dir", str(parity_dir),
                    "--checkpoint", str(root / "best.pt"),
                    "--metrics", str(metrics_path),
                    "--epochs", "1",
                    "--patience", "2",
                    "--batch-size", "2",
                    "--threads", "1",
                ]
            )
            self.assertEqual(rc, 0)
            blob = out_path.read_bytes()
            self.assertEqual(blob[:8], b"TEST3\x00\x00\x00")
            classes_len, width, height, num_floats = struct.unpack("<IIII", blob[8:24])
            self.assertEqual((classes_len, width, height), (3, 100, 48))
            expected = sum(
                out_c * in_c * 9 + out_c
                for in_c, out_c in ((1, 32), (32, 64), (64, 128), (128, 256))
            )
            expected += 256 * 2
            for _ in range(2):
                expected += 256 * 3 + 256 + 256 * 256 + 256
            expected += 3 * 256 + 3
            self.assertEqual(num_floats, expected)
            parity = json.loads((parity_dir / "parity.json").read_text(encoding="utf-8"))
            self.assertEqual(parity["arch"], "crnn_conv2")
            self.assertEqual(len(parity["cases"][0]["logits"]), 25)


if __name__ == "__main__":
    unittest.main()
