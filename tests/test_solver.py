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
            # 字形紧邻左右两侧的微小引号刻度；如果不在分组前
            # 过滤掉，它们会并入边界框。
            image[start + 9 : start + 14, x - 3] = 40
            image[start + 9 : start + 14, x + 17] = 40
        _, glyphs = caption_templates(image, start)
        self.assertEqual(len(glyphs), 3)
        self.assertEqual([box[:4] for box in glyphs], glyph_boxes)

    @unittest.skipUnless(CV2, "opencv not installed")
    def test_caption_templates_chinese_slots_and_fragmented_strokes(self):
        image = np.full((192, 272), 255, dtype=np.uint8)
        start = caption_start(image)
        # 中文提示词：前四个字合并成较宽块，“击”字形大小但不能被当成目标字。
        image[start + 9 : start + 25, 18:84] = 40
        image[start + 9 : start + 24, 87:102] = 40
        # 目标 1：普通字形。
        image[start + 9 : start + 24, 120:136] = 40
        # 目标 2：模拟“川”的三根分离竖笔，不能被漏掉。
        image[start + 9 : start + 24, 161:164] = 40
        image[start + 10 : start + 23, 168:169] = 40
        image[start + 9 : start + 24, 174:175] = 40
        # 目标 3：普通字形。
        image[start + 9 : start + 24, 202:217] = 40
        # 引号短划应被忽略。
        for x in (113, 116, 137, 141, 153, 157):
            image[start + 9 : start + 14, x : x + 1] = 40
        _, glyphs = caption_templates(image, start)
        self.assertEqual(len(glyphs), 3)
        self.assertEqual(
            [box[:4] for box in glyphs],
            [[120, 9, 135, 23], [161, 9, 174, 23], [202, 9, 216, 23]],
        )


if __name__ == "__main__":
    unittest.main()
