"""三向字形匹配指标（不依赖 OpenCV/torch）。"""

from __future__ import annotations

import numpy as np


def three_way_accuracy(
    anchor_embeddings: np.ndarray, scene_embeddings: np.ndarray
) -> tuple[float, float]:
    """锚点中自身场景为最近邻的比例，以及图像级的精确匹配率。"""
    similarity = anchor_embeddings @ scene_embeddings.T
    best = similarity.argmax(axis=1)
    correct = sum(int(best[i] == i) for i in range(len(best)))
    return correct / len(best), float(correct == len(best))
