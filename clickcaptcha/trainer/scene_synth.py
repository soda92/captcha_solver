"""Synthetic full scenes with glyph-center heatmaps for detector training."""

from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .synth import available_fonts

HEIGHT = 96
WIDTH = 136


class SceneBackgrounds:
    def __init__(self, image_paths: list[Path], seed: int = 0):
        self.rng = random.Random(seed)
        self.photos: list[np.ndarray] = []
        for path in image_paths:
            try:
                image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            except Exception:  # noqa: BLE001 - unreadable sample
                continue
            if image is None:
                continue
            # Photo area only (the caption strip is the bottom ~17%).
            photo = image[: int(image.shape[0] * 0.82), :]
            if photo.shape[0] < HEIGHT or photo.shape[1] < WIDTH:
                continue
            self.photos.append(photo)

    def patch(self) -> np.ndarray:
        if self.photos and self.rng.random() < 0.9:
            photo = self.rng.choice(self.photos)
            max_y = photo.shape[0] - HEIGHT
            max_x = photo.shape[1] - WIDTH
            y = self.rng.randrange(0, max_y + 1) if max_y > 0 else 0
            x = self.rng.randrange(0, max_x + 1) if max_x > 0 else 0
            patch = photo[y : y + HEIGHT, x : x + WIDTH]
            if patch.shape == (HEIGHT, WIDTH):
                return patch.astype(np.float32)
        mean = self.rng.uniform(40, 200)
        noise = np.asarray(Image.effect_noise((WIDTH, HEIGHT), self.rng.uniform(8, 40)))
        return np.clip(mean + noise, 0, 255).astype(np.float32)


class SceneSynth:
    def __init__(self, chars: str, backgrounds: SceneBackgrounds, seed: int = 0):
        self.chars = [c for c in dict.fromkeys(chars) if c.strip()]
        self.backgrounds = backgrounds
        self.fonts = available_fonts()
        self.rng = random.Random(seed)

    def sample(self) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int, int]]]:
        canvas = self.backgrounds.patch()
        heatmap = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
        centers: list[tuple[int, int, int]] = []
        occupied: list[tuple[int, int, int]] = []
        for _ in range(self.rng.randint(4, 6)):
            char = self.rng.choice(self.chars)
            size = self.rng.randint(10, 20)
            font = ImageFont.truetype(self.rng.choice(self.fonts), size)
            width, height = font.getbbox(char)[2:] or (size, size)
            glyph = Image.new("L", (width + 10, height + 10), 0)
            draw = ImageDraw.Draw(glyph)
            draw.text(
                (5, 5),
                char,
                font=font,
                fill=self.rng.randint(210, 255),
                stroke_width=self.rng.randint(1, 2),
                stroke_fill=self.rng.randint(10, 90),
            )
            glyph = glyph.rotate(
                self.rng.uniform(-30, 30), expand=True, resample=Image.BICUBIC
            )
            mask = np.asarray(glyph, dtype=np.float32) / 255.0
            gh, gw = mask.shape
            if gh >= HEIGHT or gw >= WIDTH:
                continue
            placed = False
            for _ in range(12):
                x = self.rng.randint(0, WIDTH - gw)
                y = self.rng.randint(0, HEIGHT - gh)
                cx, cy = x + gw // 2, y + gh // 2
                if all(
                    abs(cx - ox) > 22 or abs(cy - oy) > 22
                    for ox, oy, _ in occupied
                ):
                    region = canvas[y : y + gh, x : x + gw]
                    canvas[y : y + gh, x : x + gw] = region * (1 - mask) + 255.0 * mask
                    occupied.append((cx, cy, max(gw, gh)))
                    centers.append((cx, cy, max(gw, gh)))
                    sigma = max(2.0, max(gw, gh) / 4)
                    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH]
                    heatmap += np.exp(
                        -((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma * sigma)
                    )
                    placed = True
                    break
            if not placed:
                continue
        heatmap = np.clip(heatmap, 0, 1)
        image = np.clip(canvas, 0, 255) / 255.0
        return image.astype(np.float32), heatmap.astype(np.float32), centers
