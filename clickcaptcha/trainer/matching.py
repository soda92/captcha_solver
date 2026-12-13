"""Three-way glyph matching metric (no OpenCV/torch dependency)."""

from __future__ import annotations

import numpy as np


def three_way_accuracy(
    anchor_embeddings: np.ndarray, scene_embeddings: np.ndarray
) -> tuple[float, float]:
    """Fraction of anchors whose own scene is nearest, and image-level exact."""
    similarity = anchor_embeddings @ scene_embeddings.T
    best = similarity.argmax(axis=1)
    correct = sum(int(best[i] == i) for i in range(len(best)))
    return correct / len(best), float(correct == len(best))
