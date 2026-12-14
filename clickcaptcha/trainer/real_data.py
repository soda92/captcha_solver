"""Real-label data for evaluating a glyph embedder.

Uses the caption parser (three trailing glyphs) and the clicked points: for
each image the three caption glyphs are anchors and the three patches around
the clicked points are their scene matches. The matching task is deliberately
small but honest — it measures whether the embedding can tell the three
requested characters apart, without needing a glyph detector.
"""

from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageChops

from clickcaptcha.labeler.config import default_samples
from clickcaptcha.labeler.store import load_index
from clickcaptcha.solver import caption_start, caption_templates

from .matching import three_way_accuracy

SIZE = 32
SCENE_CROP = 44


def _square(image: Image.Image, size: int = SIZE) -> np.ndarray:
    width, height = image.size
    side = max(width, height)
    canvas = Image.new("L", (side, side), 255)
    canvas.paste(image, ((side - width) // 2, (side - height) // 2))
    return (
        np.asarray(canvas.resize((size, size), Image.BILINEAR), dtype=np.float32)
        / 255.0
    )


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


def _box_crop(gray: np.ndarray, box: list[int]) -> np.ndarray:
    height, width = gray.shape
    x0 = max(0, min(width - 1, int(box[0])))
    y0 = max(0, min(height - 1, int(box[1])))
    x1 = max(x0 + 1, min(width, int(box[2]) + 1))
    y1 = max(y0 + 1, min(height, int(box[3]) + 1))
    return _square(Image.fromarray(gray[y0:y1, x0:x1]))


def load_real_samples(
    samples_root: Path | None = None,
    provider: str = "atrust",
    detector=None,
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
        boxes = entry.get("boxes") or []
        prompts = {
            int(box["order"]): box["box"]
            for box in boxes
            if box.get("role") == "prompt" and box.get("order") and box.get("box")
        }
        targets = {
            int(box["target_order"]): box["box"]
            for box in boxes
            if box.get("role") == "glyph" and box.get("target_order") and box.get("box")
        }
        if all(order in prompts for order in (1, 2, 3)) and all(
            order in targets for order in (1, 2, 3)
        ):
            samples.append(
                {
                    "name": path.name,
                    "anchors": [_box_crop(image, prompts[i]) for i in (1, 2, 3)],
                    "scenes": [_box_crop(image, targets[i]) for i in (1, 2, 3)],
                }
            )
            continue
        start = caption_start(image)
        _, glyphs = caption_templates(image, start)
        points = entry.get("points") or []
        if len(glyphs) != 3 or len(points) != 3:
            continue
        centers = []
        if detector is not None:
            from clickcaptcha.detect import detect_glyphs

            centers = detect_glyphs(detector, image, threshold=0.2)
        scenes = []
        for point in points:
            crop_point = point
            if centers:
                nearest = min(
                    centers,
                    key=lambda c: (c[0] - point[0]) ** 2 + (c[1] - point[1]) ** 2,
                )
                if (nearest[0] - point[0]) ** 2 + (nearest[1] - point[1]) ** 2 <= 25**2:
                    crop_point = [nearest[0], nearest[1]]
            scenes.append(_scene_crop(image, crop_point))
        samples.append(
            {
                "name": path.name,
                "anchors": [_caption_crop(image, start, box) for box in glyphs],
                "scenes": scenes,
            }
        )
    return samples


def pixel_baseline(sample: dict) -> tuple[float, float]:
    """Raw-pixel cosine baseline for the same three-way task."""
    anchors = np.stack([a.reshape(-1) for a in sample["anchors"]])
    scenes = np.stack([s.reshape(-1) for s in sample["scenes"]])
    anchors = anchors / (np.linalg.norm(anchors, axis=1, keepdims=True) + 1e-8)
    scenes = scenes / (np.linalg.norm(scenes, axis=1, keepdims=True) + 1e-8)
    return three_way_accuracy(anchors, scenes)


class RealPairs:
    """Augmented triplets sampled from labeled images.

    Anchor: caption glyph (slightly rotated/blurred).
    Positive: the clicked scene patch for that glyph, shifted/scaled/contrasted
    to simulate click-position and rendering variance.
    Negative: another requested glyph from the same image, or a random scene
    patch from another image.
    """

    def __init__(
        self,
        samples: list[dict],
        seed: int = 0,
        backgrounds: list[np.ndarray] | None = None,
        background_prob: float = 0.0,
    ):
        self.samples = samples
        self.backgrounds = backgrounds or []
        self.background_prob = background_prob
        self.rng = random.Random(seed)

    def _augment(self, patch: np.ndarray, scene: bool) -> np.ndarray:
        image = Image.fromarray((patch * 255).astype(np.uint8))
        if scene:
            angle = self.rng.uniform(-15, 15)
            image = image.rotate(angle, resample=Image.BICUBIC, fillcolor=0)
            image = ImageChops.offset(
                image, self.rng.randint(-6, 6), self.rng.randint(-6, 6)
            )
            scale = self.rng.uniform(0.9, 1.12)
            size = max(8, int(32 * scale))
            image = image.resize((size, size), Image.BILINEAR).resize(
                (32, 32), Image.BILINEAR
            )
            array = np.asarray(image, dtype=np.float32)
            array = array * self.rng.uniform(0.85, 1.15) + self.rng.uniform(-15, 15)
        else:
            angle = self.rng.uniform(-4, 4)
            image = image.rotate(angle, resample=Image.BICUBIC, fillcolor=255)
            array = np.asarray(image, dtype=np.float32)
        return np.clip(array, 0, 255) / 255.0

    def triplet(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        sample = self.rng.choice(self.samples)
        index = self.rng.randrange(3)
        anchor = self._augment(sample["anchors"][index], scene=False)
        positive = self._augment(sample["scenes"][index], scene=True)
        candidates = [sample["scenes"][j] for j in range(3) if j != index]
        if self.rng.random() < 0.5:
            other = self.rng.choice(self.samples)
            candidates.append(other["scenes"][self.rng.randrange(3)])
        if self.backgrounds and self.rng.random() < self.background_prob:
            # Teach the embedding that plain photo texture is not a glyph.
            negative_patch = self.rng.choice(self.backgrounds)
        else:
            negative_patch = self.rng.choice(candidates)
        negative = self._augment(negative_patch, scene=True)
        return anchor, positive, negative
