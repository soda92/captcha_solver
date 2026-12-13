import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from clickcaptcha.labeler import label_from_points, sanitize_code, save_sample


class LabelerHelpersTest(unittest.TestCase):
    def test_label_from_points_is_filename_safe(self):
        self.assertEqual(label_from_points([[10, 20], [3, 4]]), "x10y20x3y4")

    def test_label_from_points_is_bounded(self):
        label = label_from_points([[i, i] for i in range(20)])
        self.assertLessEqual(len(label), 46)

    def test_sanitize_code(self):
        self.assertEqual(sanitize_code(" a-b 3C4 "), "ab3C4")


class SaveSampleTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.image = self.root / "inbox.jpg"
        Image.new("RGB", (272, 192), "white").save(self.image, format="JPEG")

    def tearDown(self):
        self.tmp.cleanup()

    def test_click_sample_layout_and_duplicate(self):
        saved = save_sample(
            sample_root=self.root / "samples",
            provider="atrust",
            image_path=self.image,
            gateway="https://example:4431",
            kind="click",
            points=[[10, 20], [30, 40]],
            mode="click",
        )
        self.assertIsNotNone(saved)
        self.assertTrue(saved.is_file())
        self.assertFalse(self.image.exists(), "inbox image should be consumed")
        index = saved.parent / "index.jsonl"
        record = json.loads(index.read_text().splitlines()[0])
        self.assertEqual(record["kind"], "click")
        self.assertEqual(record["points"], [[10, 20], [30, 40]])
        self.assertEqual(record["image_sha256"][:12], saved.stem.split("_")[-1])

        # Same image again is a duplicate, not a second file.
        self.image.write_bytes(saved.read_bytes())
        again = save_sample(
            sample_root=self.root / "samples",
            provider="atrust",
            image_path=self.image,
            gateway="https://example:4431",
            kind="click",
            points=[[10, 20], [30, 40]],
        )
        self.assertIsNone(again)

    def test_text_sample(self):
        saved = save_sample(
            sample_root=self.root / "samples",
            provider="vone",
            image_path=self.image,
            gateway="g:1443",
            kind="text",
            code="Ab3d",
            mode="text",
        )
        self.assertIsNotNone(saved)
        self.assertTrue(saved.stem.startswith("Ab3d_"))


if __name__ == "__main__":
    unittest.main()
