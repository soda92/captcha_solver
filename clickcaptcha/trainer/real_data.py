"""Real-label data for evaluating a glyph embedder.

Uses the caption parser (three trailing glyphs) and the clicked points: for
each image the three caption glyphs are anchors and the three patches around
the clicked points are their scene matches. The matching task is deliberately
small but honest — it measures whether the embedding can tell the three
requested characters apart, without needing a glyph detector.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from clickcaptcha.labeler.config import default_samples
from clickcaptcha.labeler.store import load_index
from clickcaptcha.solver import caption_start, caption_templates

SIZE = 32
SCENE_CROP = 44


def _square(image: Image.Image, size: int = SIZE) -> np.ndarray:
    width, height = image.size
    side = max(width, height)
    canvas = Image.new("L", (side, side), 255)
    canvas.paste(image, ((side - width) // 2, (side - height) // 2))
    return np.asarray(canvas.resize((size, size), Image.BILINEAR), dtype=np.float32) / 255.0


def _caption_crop(gray: np.ndarray, start: int, box: list[int]) -> np.ndarray:
    x0, y0, x1, y1 = box[0], box[1], box[2], box[3]
    crop = Image.fromarray(gray[start + y0 : start + y1 + 1, x0 : x1 + 1])
    return _square(crop)


def _scene_crop(gray: np.ndarray, point: list[int]) -> np.ndarray:
    x, y = int(point[0]), int(point[1])
    half = SCENE_CROP // 2
    height, width = gray.shape
    x0, x1 = max(0, x - half), min(width, x + half)
    y0, y1 = max(0, y - half), min(height, y + half)
    crop = Image.fromarray(gray[y0:y1, x0:x1])
    return _square(crop)


def load_real_samples(
    samples_root: Path | None = None, provider: str = "atrust"
) -> list[dict]:
    """Return [{'name', 'anchors': [32x32], 'scenes': [32x32]}] per usable image."""
    root = samples_root or default_samples()
    samples = []
    for entry in load_index(root, provider):
        if (entry.get("kind") or "click") != "click" or not entry.get("_file"):
            continue
        path = Path(entry["_file"])
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            continue
        start = caption_start(image)
        _, glyphs = caption_templates(image, start)
        points = entry.get("points") or []
        if len(glyphs) != 3 or len(points) != 3:
            continue
        samples.append(
            {
                "name": path.name,
                "anchors": [_caption_crop(image, start, box) for box in glyphs],
                "scenes": [_scene_crop(image, point) for point in points],
            }
        )
    return samples


def three_way_accuracy(anchor_embeddings: np.ndarray, scene_embeddings: np.ndarray) -> tuple[float, float]:
    """Fraction of anchors whose own scene is the nearest, and image-level exact."""
    similarity = anchor_embeddings @ scene_embeddings.T
    best = similarity.argmax(axis=1)
    correct = sum(int(best[i] == i) for i in range(len(best)))
    return correct / len(best), float(correct == len(best))


def pixel_baseline(sample: dict) -> tuple[float, float]:
    """Raw-pixel cosine baseline for the same three-way task."""
    anchors = np.stack([a.reshape(-1) for a in sample["anchors"]])
    scenes = np.stack([s.reshape(-1) for s in sample["scenes"]])
    anchors = anchors / (np.linalg.norm(anchors, axis=1, keepdims=True) + 1e-8)
    scenes = scenes / (np.linalg.norm(scenes, axis=1, keepdims=True) + 1e-8)
    return three_way_accuracy(anchors, scenes)
