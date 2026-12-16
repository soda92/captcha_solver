"""Detector inference: heatmap -> glyph-center candidates."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from clickcaptcha.trainer.detector import GlyphDetector

HEIGHT = 96
WIDTH = 136
PHOTO_RATIO = 0.82


def load_detector(path: Path | str) -> GlyphDetector:
    checkpoint = torch.load(path, map_location="cpu")
    model = GlyphDetector()
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


def detect_glyphs(
    model: GlyphDetector,
    gray: np.ndarray,
    threshold: float = 0.30,
    min_distance: int = 14,
    max_peaks: int = 14,
) -> list[tuple[int, int, float]]:
    """Return candidate centers (x, y, score) in the original image."""
    height, width = gray.shape
    photo = gray[: int(height * PHOTO_RATIO), :]
    resized = cv2.resize(photo, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    tensor = torch.from_numpy(resized.astype(np.float32) / 255.0)[None, None, :, :]
    with torch.no_grad():
        heatmap = model(tensor)[0, 0].numpy()
    heatmap = cv2.resize(
        heatmap, (photo.shape[1], photo.shape[0]), interpolation=cv2.INTER_LINEAR
    )

    local_max = cv2.dilate(heatmap, np.ones((2 * min_distance // 2 + 1,) * 2, np.uint8))
    peaks = (heatmap >= local_max - 1e-6) & (heatmap >= threshold)
    ys, xs = np.nonzero(peaks)
    candidates = sorted(
        ((int(x), int(y), float(heatmap[y, x])) for x, y in zip(xs, ys)),
        key=lambda item: -item[2],
    )
    selected: list[tuple[int, int, float]] = []
    for x, y, score in candidates:
        if all(
            (x - sx) ** 2 + (y - sy) ** 2 > min_distance**2 for sx, sy, _ in selected
        ):
            selected.append((x, y, score))
        if len(selected) >= max_peaks:
            break
    return selected
