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
        scenes = np.array(
            [[1.0, 0.0], [1.0, 0.0]]
        )  # second anchor also prefers scene 0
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
        # (T, B, classes): 200 wide -> T=50, 63 = blank + 62 characters.
        self.assertEqual(tuple(output.shape), (50, 2, 63))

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
