import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

from clickcaptcha.backgrounds import (
    build_background_model,
    clean_image,
    load_background_model,
    match_background,
    save_background_model,
    transparent_image,
)
from clickcaptcha.labeler import save_sample

CV2 = importlib.util.find_spec("cv2") is not None


@unittest.skipUnless(CV2, "opencv not installed")
class BackgroundModelTest(unittest.TestCase):
    def setUp(self):
        import cv2

        self.cv2 = cv2
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.samples = self.root / "samples"
        self.images = self.root / "images"
        self.images.mkdir()
        self.height = 100
        self.width = 120
        self.start = 68
        rng = np.random.default_rng(7)
        self.backgrounds = [
            rng.integers(30, 150, size=(self.start, self.width, 3), dtype=np.uint8),
            rng.integers(160, 250, size=(self.start, self.width, 3), dtype=np.uint8),
        ]

    def tearDown(self):
        self.tmp.cleanup()

    def _make_image(self, kind: int, glyph_index: int, name: str) -> Path:
        image = np.full((self.height, self.width, 3), 240, dtype=np.uint8)
        image[: self.start] = self.backgrounds[kind]
        x = 8 + glyph_index * 16
        y = 8 + (glyph_index % 3) * 14
        image[y : y + 12, x : x + 12] = 255
        image[self.start : self.start + 4, :] = 0
        path = self.images / name
        self.cv2.imwrite(str(path), image)
        return path

    def _save(self, kind: int, glyph_index: int, name: str):
        path = self._make_image(kind, glyph_index, name)
        save_sample(
            sample_root=self.samples,
            provider="atrust",
            image_path=path,
            gateway="g",
            kind="click",
            points=[[10 + glyph_index * 16, 12 + (glyph_index % 3) * 14]],
            extra={"photo_start": self.start},
        )

    def test_build_match_clean_and_roundtrip(self):
        for kind in (0, 1):
            for glyph_index in range(4):
                self._save(kind, glyph_index, f"k{kind}-{glyph_index}.png")
        model = build_background_model(
            self.samples,
            "atrust",
            distance_threshold=18.0,
            min_cluster_size=2,
            iterations=1,
        )
        self.assertEqual(len(model.templates), 2)

        probe = self.cv2.imread(
            str(self._make_image(1, 6, "probe.png")), self.cv2.IMREAD_COLOR
        )
        template = match_background(probe, model)
        self.assertIsNotNone(template)
        cleaned, mask = clean_image(probe, model, threshold=25)
        self.assertIsNotNone(mask)
        self.assertGreater(int(mask.sum()), 40)
        self.assertEqual(int(cleaned[self.start - 20, 20, 0]), 128)
        glyph_y = 8 + (6 % 3) * 14
        glyph_x = 8 + 6 * 16
        self.assertTrue(mask[glyph_y + 5, glyph_x + 5])
        self.assertEqual(int(cleaned[glyph_y + 5, glyph_x + 5, 0]), 255)

        rgba, rgba_template = transparent_image(probe, model, threshold=25)
        self.assertIsNotNone(rgba_template)
        self.assertEqual(rgba.shape, (self.height, self.width, 4))
        self.assertEqual(int(rgba[self.start - 20, 20, 3]), 0)
        self.assertEqual(int(rgba[glyph_y + 5, glyph_x + 5, 3]), 255)
        self.assertEqual(int(rgba[self.height - 1, 0, 3]), 255)

        model_path = self.root / "backgrounds.npz"
        save_background_model(model, model_path)
        loaded = load_background_model(model_path)
        self.assertEqual(len(loaded.templates), len(model.templates))
        np.testing.assert_array_equal(
            loaded.templates[0].template, model.templates[0].template
        )
        self.assertIsNone(clean_image(probe, None)[1])


if __name__ == "__main__":
    unittest.main()
