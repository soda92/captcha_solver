import unittest
from unittest import mock

import numpy as np

from clickcaptcha.atrust.matcher import match_candidates
from clickcaptcha.atrust.ocr import (
    DEFAULT_OCR_ROTATIONS,
    prepare_candidate_crop,
    primary_char,
    rotate_image,
)


class FakeOcr:
    def __init__(self, scores):
        self.scores = np.asarray(scores, dtype=np.float32)

    def score_matrix(self, image_bgr, gray, start, glyph_boxes, candidate_boxes):
        return self.scores


class AtrustOcrHelperTest(unittest.TestCase):
    def test_primary_char_skips_whitespace(self):
        self.assertEqual(primary_char(" 通元"), "通")
        self.assertEqual(primary_char(""), "")

    def test_soft_mask_crop_is_dark_glyph_on_white_border(self):
        image = np.full((40, 40, 3), 128, dtype=np.uint8)
        # 中间画一个亮色字形像素块。
        image[12:22, 12:22] = 255
        crop = prepare_candidate_crop(image, (10, 10, 25, 25))
        self.assertEqual(crop.shape[0] > 15, True)
        self.assertEqual(crop.shape[1] > 15, True)
        # 外圈 padding 是白色，内部亮字形被转换为深色。
        self.assertTrue(np.all(crop[:8, :] == 255))
        self.assertLess(int(crop.min()), 50)

    def test_rotate_image_keeps_shape_and_white_background(self):
        image = np.full((32, 32), 255, dtype=np.uint8)
        rotated = rotate_image(image, 10)
        self.assertEqual(rotated.shape, image.shape)
        self.assertTrue(np.all(rotated == 255))
        self.assertEqual(rotate_image(image, 0).shape, image.shape)

    def test_match_candidates_accepts_optional_ocr_bonus(self):
        candidate_boxes = [
            (0.0, 0.0, 10.0, 10.0, 0.9),
            (20.0, 0.0, 30.0, 10.0, 0.9),
            (40.0, 0.0, 50.0, 10.0, 0.9),
        ]
        gray = np.zeros((80, 100), dtype=np.uint8)
        caption = np.zeros((30, 100), dtype=np.uint8)
        glyph_boxes = [[0, 0, 5, 5], [10, 0, 15, 5], [20, 0, 25, 5]]
        image_bgr = np.zeros((80, 100, 3), dtype=np.uint8)
        fake_ocr = FakeOcr([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
        with mock.patch(
            "clickcaptcha.atrust.matcher._local_match_score",
            return_value=(0.0, 0, 0),
        ):
            result = match_candidates(
                gray,
                start=50,
                caption=caption,
                glyph_boxes=glyph_boxes,
                candidate_boxes=candidate_boxes,
                embedder=None,
                image_bgr=image_bgr,
                ocr=fake_ocr,
                ocr_weight=1.0,
            )
        self.assertEqual(result["coordinates"], [[45, 5], [5, 5], [25, 5]])
        self.assertEqual(len(DEFAULT_OCR_ROTATIONS), 5)

    def test_match_candidates_ignores_ocr_when_weight_zero(self):
        candidate_boxes = [
            (0.0, 0.0, 10.0, 10.0, 0.9),
            (20.0, 0.0, 30.0, 10.0, 0.9),
            (40.0, 0.0, 50.0, 10.0, 0.9),
        ]
        gray = np.zeros((80, 100), dtype=np.uint8)
        caption = np.zeros((30, 100), dtype=np.uint8)
        glyph_boxes = [[0, 0, 5, 5], [10, 0, 15, 5], [20, 0, 25, 5]]
        fake_ocr = FakeOcr([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
        with mock.patch(
            "clickcaptcha.atrust.matcher._local_match_score",
            return_value=(0.0, 0, 0),
        ):
            result = match_candidates(
                gray,
                start=50,
                caption=caption,
                glyph_boxes=glyph_boxes,
                candidate_boxes=candidate_boxes,
                embedder=None,
                image_bgr=np.zeros((80, 100, 3), dtype=np.uint8),
                ocr=fake_ocr,
                ocr_weight=0.0,
            )
        self.assertEqual(result["coordinates"], [[5, 5], [25, 5], [45, 5]])


if __name__ == "__main__":
    unittest.main()
