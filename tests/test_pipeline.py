import tempfile
import unittest
from pathlib import Path

from PIL import Image

from clickcaptcha.labeler import save_sample
from clickcaptcha.pipeline import (
    _val_member,
    format_report,
    select_entries,
)


class PipelineHelpersTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.samples = self.root / "samples"
        self.samples.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def _save(self, name, points):
        image = self.root / name
        Image.new("RGB", (60, 40), "white").save(image)
        save_sample(
            sample_root=self.samples,
            provider="atrust",
            image_path=image,
            gateway="g",
            kind="click",
            points=points,
        )

    def test_split_is_deterministic_and_partitions_entries(self):
        self._save("one.png", [[10, 10]])
        self._save("two.png", [[20, 20]])
        self._save("three.png", [[30, 30]])
        all_entries = select_entries(self.samples, "atrust", split="all")
        train = select_entries(self.samples, "atrust", split="train")
        val = select_entries(self.samples, "atrust", split="val")
        self.assertEqual(len(all_entries), 3)
        self.assertEqual(len(train) + len(val), 3)
        self.assertEqual(
            {e["image_sha256"] for e in train}
            | {e["image_sha256"] for e in val},
            {e["image_sha256"] for e in all_entries},
        )
        for entry in all_entries:
            is_val = _val_member(entry, 0.2)
            self.assertEqual(
                entry["image_sha256"]
                in {e["image_sha256"] for e in val},
                is_val,
            )
        with self.assertRaises(ValueError):
            select_entries(self.samples, "atrust", split="bad")

    def test_format_report(self):
        report = format_report(
            {
                "split": "val",
                "images": 10,
                "evaluated": 9,
                "failures": 1,
                "tolerance_px": 15.0,
                "detector_conf": 0.15,
                "detector_imgsz": 416,
                "detector_target_hits": 27,
                "detector_target_total": 30,
                "detector_recall": 0.9,
                "candidates_avg": 5.2,
                "candidates_max": 8,
                "point_correct": 18,
                "point_total": 27,
                "point_accuracy": 0.6667,
                "exact": 4,
                "exact_rate": 0.4,
                "mean_error_px": 22.5,
                "median_error_px": 18.0,
            }
        )
        self.assertIn("val split", report)
        self.assertIn("target recall 90.0%", report)
        self.assertIn("exact 4/10", report)
        self.assertIn("mean 22.5px", report)


if __name__ == "__main__":
    unittest.main()
