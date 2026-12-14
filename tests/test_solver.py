import importlib.util
import unittest

import numpy as np

from clickcaptcha.solver import _is_quote, caption_start, caption_templates

CV2 = importlib.util.find_spec("cv2") is not None


class CaptionTests(unittest.TestCase):
    def test_quote_tick_shape(self):
        self.assertTrue(_is_quote([10, 9, 11, 13, 5]))
        self.assertTrue(_is_quote([10, 9, 11, 14, 6]))
        self.assertFalse(_is_quote([10, 9, 25, 23, 90]))
        self.assertFalse(_is_quote([10, 9, 13, 14, 12]))

    @unittest.skipUnless(CV2, "opencv not installed")
    def test_caption_templates_excludes_quote_ticks(self):
        image = np.full((150, 140), 255, dtype=np.uint8)
        start = caption_start(image)
        glyph_boxes = []
        for x in (20, 60, 100):
            image[start + 9 : start + 24, x : x + 15] = 40
            glyph_boxes.append([x, 9, x + 14, 23])
            # Tiny quote ticks immediately left/right of the glyph; they
            # would merge into the box if not filtered before grouping.
            image[start + 9 : start + 14, x - 3] = 40
            image[start + 9 : start + 14, x + 17] = 40
        _, glyphs = caption_templates(image, start)
        self.assertEqual(len(glyphs), 3)
        self.assertEqual([box[:4] for box in glyphs], glyph_boxes)


if __name__ == "__main__":
    unittest.main()
