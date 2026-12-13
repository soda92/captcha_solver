import unittest

import numpy as np

from solver.decoder import decode_ctc

# blank, A, B
IDX_TO_CHAR = {0: "-", 1: "A", 2: "B"}


def log_probs(rows):
    """Build a (T, 1, C) log-prob array from [[p_blank, p_A, p_B], ...]."""
    data = np.log(np.maximum(np.asarray(rows, dtype=np.float64), 1e-12))
    return data.reshape(len(rows), 1, 3)


class DecodeCTCTest(unittest.TestCase):
    def test_decodes_sequence_and_collapses_repeats(self):
        # blank, A, A, B -> "AB"
        text, confidence = decode_ctc(
            log_probs(
                [
                    [0.90, 0.05, 0.05],
                    [0.05, 0.90, 0.05],
                    [0.05, 0.85, 0.10],
                    [0.05, 0.05, 0.90],
                ]
            ),
            IDX_TO_CHAR,
        )
        self.assertEqual(text, "AB")
        self.assertAlmostEqual(confidence, 0.90, places=6)

    def test_blank_separated_repeats_are_kept(self):
        # A, blank, A -> "AA"
        text, _ = decode_ctc(
            log_probs(
                [
                    [0.05, 0.90, 0.05],
                    [0.90, 0.05, 0.05],
                    [0.05, 0.90, 0.05],
                ]
            ),
            IDX_TO_CHAR,
        )
        self.assertEqual(text, "AA")

    def test_no_characters_means_zero_confidence(self):
        text, confidence = decode_ctc(log_probs([[0.90, 0.05, 0.05]]), IDX_TO_CHAR)
        self.assertEqual(text, "")
        self.assertEqual(confidence, 0.0)

    def test_batch_dimension_is_ignored(self):
        text, _ = decode_ctc(
            log_probs([[0.05, 0.90, 0.05]]), IDX_TO_CHAR
        )
        self.assertEqual(text, "A")

    def test_confidence_is_the_weakest_character(self):
        text, confidence = decode_ctc(
            log_probs(
                [
                    [0.01, 0.99, 0.0],
                    [0.0, 0.49, 0.51],
                ]
            ),
            IDX_TO_CHAR,
        )
        self.assertEqual(text, "AB")
        self.assertAlmostEqual(confidence, 0.51, places=6)


if __name__ == "__main__":
    unittest.main()
