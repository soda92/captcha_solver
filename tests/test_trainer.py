import importlib.util
import unittest

import numpy as np

from clickcaptcha.trainer.matching import three_way_accuracy

TORCH = importlib.util.find_spec("torch") is not None


class ThreeWayAccuracyTest(unittest.TestCase):
    def test_perfect_matching(self):
        anchors = np.eye(3)
        accuracy, exact = three_way_accuracy(anchors, anchors)
        self.assertEqual(accuracy, 1.0)
        self.assertEqual(exact, 1.0)

    def test_partial_matching(self):
        anchors = np.array([[1.0, 0.0], [0.0, 1.0]])
        scenes = np.array([[1.0, 0.0], [1.0, 0.0]])  # 第二个锚点也更倾向于场景 0
        accuracy, exact = three_way_accuracy(anchors, scenes)
        self.assertEqual(accuracy, 0.5)
        self.assertEqual(exact, 0.0)


@unittest.skipUnless(TORCH, "torch not installed (requirements-train.txt)")
class EmbedderTest(unittest.TestCase):
    def test_forward_is_normalised(self):
        import torch

        from clickcaptcha.trainer.model import Embedder

        model = Embedder(64)
        output = model(torch.rand(4, 1, 32, 32))
        self.assertEqual(tuple(output.shape), (4, 64))
        lengths = output.norm(dim=1)
        self.assertTrue(torch.allclose(lengths, torch.ones_like(lengths), atol=1e-5))

    def test_detector_forward_shape(self):
        import torch

        from clickcaptcha.trainer.detector import GlyphDetector

        model = GlyphDetector()
        output = model(torch.rand(2, 1, 96, 136))
        self.assertEqual(tuple(output.shape), (2, 1, 96, 136))
        self.assertGreaterEqual(float(output.min()), 0.0)
        self.assertLessEqual(float(output.max()), 1.0)

    def test_vone_beam_decode_forces_four_characters(self):
        import numpy as np

        from solver.ml_solver import ctc_prefix_beam_decode

        logits = np.full((5, 4), -10.0)
        logits[:, 0] = -10.0
        logits[0, 1] = -0.1
        logits[1, 0] = -0.1
        logits[2, 2] = -0.1
        logits[3, 0] = -0.1
        logits[4, 3] = -0.1

        prefix, _ = ctc_prefix_beam_decode(logits, beam=4)
        self.assertEqual(prefix, (1, 2, 3))
        forced, _ = ctc_prefix_beam_decode(logits, beam=4, max_len=4)
        self.assertEqual(len(forced), 4)

    def test_vone_bilstm_forward_shape(self):
        import torch

        from solver.ml_solver import CRNNBiLSTM

        model = CRNNBiLSTM(63)
        output = model(torch.rand(2, 1, 60, 200))
        # (T, B, classes)：宽度 200 -> T=50，63 = blank + 62 个字符。
        self.assertEqual(tuple(output.shape), (50, 2, 63))

    def test_vone_augment_stays_binary(self):
        from PIL import Image

        from clickcaptcha.trainer.train_vone import VoneDataset

        source = Image.new("L", (200, 60), 255)
        for x in range(20, 180, 8):
            for y in range(15, 45):
                source.putpixel((x, y), 0)
        dataset = VoneDataset([], "0123")
        augmented = dataset._augment(source)
        self.assertEqual(augmented.size, source.size)
        self.assertEqual(set(augmented.getdata()), {0, 255})

    def test_lr_factor_warmup_and_cosine(self):
        from clickcaptcha.trainer.train_vone import lr_factor

        self.assertAlmostEqual(lr_factor(1, 10, 5, "constant"), 0.1)
        self.assertAlmostEqual(lr_factor(5, 10, 5, "constant"), 1.0)
        cosine = [lr_factor(e, 10, 0, "cosine") for e in range(1, 11)]
        self.assertGreater(cosine[0], 0.9)
        self.assertLess(cosine[0], 1.0)
        self.assertAlmostEqual(cosine[-1], 0.05)
        self.assertTrue(all(a >= b for a, b in zip(cosine, cosine[1:])))

    def test_real_pairs_curve_aug_and_hard_negative(self):
        from clickcaptcha.trainer.real_data import RealPairs

        samples = [
            {
                "anchors": [np.full((32, 32), 0.2, dtype=np.float32) for _ in range(3)],
                "scenes": [
                    np.full((32, 32), 0.3 + 0.1 * i, dtype=np.float32)
                    for i in range(3)
                ],
                "distractors": [np.full((32, 32), 0.8, dtype=np.float32)],
                "edited": True,
            }
        ]
        pairs = RealPairs(
            samples,
            seed=1,
            curve_aug=True,
            hard_negative_prob=1.0,
            sample_weights=[2.0],
        )
        pairs.hard_negatives[(0, 0)] = ("distractor", 0)
        anchor, positive, negative = pairs.triplet()
        for patch in (anchor, positive, negative):
            self.assertEqual(patch.shape, (32, 32))
            self.assertGreaterEqual(float(patch.min()), 0.0)
            self.assertLessEqual(float(patch.max()), 1.0)
        self.assertFalse(np.allclose(positive, negative))

    def test_triplet_loss(self):
        import torch

        from clickcaptcha.trainer.model import triplet_loss

        anchor = torch.tensor([[1.0, 0.0]])
        positive = torch.tensor([[0.9, 0.1]])
        negative = torch.tensor([[0.0, 1.0]])
        positive = positive / positive.norm(dim=1, keepdim=True)
        negative = negative / negative.norm(dim=1, keepdim=True)
        loss = triplet_loss(anchor, positive, negative, margin=0.3)
        self.assertGreaterEqual(float(loss), 0.0)
        self.assertLess(float(loss), 1.0)


if __name__ == "__main__":
    unittest.main()
