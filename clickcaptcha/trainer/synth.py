"""Synthetic caption/scene triplets for embedding training.

Anchor: a caption-like glyph (black on white, upright).
Positive: the same character rendered scene-like (white with a dark outline,
rotated and scaled) pasted onto a photo/noise background.
Negative: a different character with the same scene augmentation.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONT_CANDIDATES = [
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Medium.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-DemiLight.ttc",
    "/usr/share/fonts/sarasa-gothic/Sarasa-Regular.ttc",
    "/usr/share/fonts/sarasa-gothic/Sarasa-SemiBold.ttc",
    "/usr/share/fonts/sarasa-gothic/Sarasa-Bold.ttc",
]
SIZE = 32


def available_fonts() -> list[str]:
    fonts = [path for path in FONT_CANDIDATES if Path(path).is_file()]
    if not fonts:
        raise RuntimeError(
            "no CJK font found; install noto-fonts-cjk or sarasa-gothic"
        )
    return fonts


class Backgrounds:
    """Photo crops used as scene backgrounds, plus synthetic fallbacks."""

    def __init__(self, image_paths: list[Path], size: int = SIZE, rng: random.Random | None = None):
        self.size = size
        self.rng = rng or random.Random()
        self.sources: list[np.ndarray] = []
        for path in image_paths:
            try:
                with Image.open(path) as image:
                    gray = np.asarray(image.convert("L"), dtype=np.float32)
            except OSError:
                continue
            if gray.shape[0] > size * 2 and gray.shape[1] > size * 2:
                self.sources.append(gray)

    def crop(self) -> np.ndarray:
        if self.sources and self.rng.random() < 0.85:
            source = self.sources[self.rng.randrange(len(self.sources))]
            max_y = source.shape[0] - self.size
            max_x = source.shape[1] - self.size
            # Prefer the photo area (upper part) when the source is a captcha.
            y = self.rng.randrange(0, max(1, int(max_y * 0.75))) if max_y > 0 else 0
            x = self.rng.randrange(0, max(1, max_x)) if max_x > 0 else 0
            patch = source[y : y + self.size, x : x + self.size]
            if patch.shape == (self.size, self.size):
                return patch.copy()
        # Synthetic fallback: smooth noise with a random mean.
        mean = self.rng.uniform(40, 200)
        noise = np.asarray(
            Image.effect_noise((self.size, self.size), self.rng.uniform(8, 40))
        ).astype(np.float32)
        return np.clip(mean + noise, 0, 255)


class SyntheticTriplets:
    def __init__(self, chars: str, backgrounds: Backgrounds, seed: int = 0):
        self.chars = [c for c in dict.fromkeys(chars) if c.strip()]
        self.backgrounds = backgrounds
        self.fonts = available_fonts()
        self.rng = random.Random(seed)

    def _font(self, size: int) -> ImageFont.FreeTypeFont:
        return ImageFont.truetype(self.rng.choice(self.fonts), size)

    def _glyph(self, char: str, size: int) -> Image.Image:
        font = self._font(size)
        width, height = font.getbbox(char)[2:] or (size, size)
        canvas = Image.new("L", (width + size, height + size), 0)
        ImageDraw.Draw(canvas).text((size // 2, size // 2), char, font=font, fill=255)
        return canvas

    def anchor(self, char: str) -> np.ndarray:
        """Caption-like: black glyph on white, upright."""
        size = self.rng.randint(18, 26)
        glyph = self._glyph(char, size)
        mask = np.asarray(glyph, dtype=np.float32) / 255.0
        canvas = 255.0 * (1.0 - mask)
        image = Image.fromarray(canvas.astype(np.uint8)).resize((SIZE, SIZE), Image.BILINEAR)
        return np.asarray(image, dtype=np.float32) / 255.0

    def scene(self, char: str) -> np.ndarray:
        """Scene-like: white outlined glyph, rotated/scaled onto a photo crop."""
        background = self.backgrounds.crop()
        size = self.rng.randint(20, 34)
        font = self._font(size)
        width, height = font.getbbox(char)[2:] or (size, size)
        glyph = Image.new("L", (width + 12, height + 12), 0)
        draw = ImageDraw.Draw(glyph)
        draw.text(
            (6, 6),
            char,
            font=font,
            fill=self.rng.randint(210, 255),
            stroke_width=self.rng.randint(1, 2),
            stroke_fill=self.rng.randint(10, 90),
        )
        angle = self.rng.uniform(-30, 30)
        glyph = glyph.rotate(angle, expand=True, resample=Image.BICUBIC)
        mask = np.asarray(glyph, dtype=np.float32) / 255.0
        patch = background.copy()
        if mask.shape[0] <= SIZE and mask.shape[1] <= SIZE:
            y = self.rng.randint(0, SIZE - mask.shape[0])
            x = self.rng.randint(0, SIZE - mask.shape[1])
            region = patch[y : y + mask.shape[0], x : x + mask.shape[1]]
            patch[y : y + mask.shape[0], x : x + mask.shape[1]] = (
                region * (1.0 - mask) + 255.0 * mask
            )
        else:
            # Glyph bigger than the canvas: scale the whole render down.
            canvas = Image.new("L", (SIZE, SIZE), 0)
            resized = glyph.resize((SIZE, SIZE), Image.BILINEAR)
            mask = np.asarray(resized, dtype=np.float32) / 255.0
            patch = patch * (1.0 - mask) + 255.0 * mask
        if self.rng.random() < 0.5:
            image = Image.fromarray(patch.astype(np.uint8)).filter(
                ImageFilter.GaussianBlur(self.rng.uniform(0.3, 0.9))
            )
            patch = np.asarray(image, dtype=np.float32)
        return np.clip(patch, 0, 255) / 255.0

    def triplet(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        char = self.rng.choice(self.chars)
        other = self.rng.choice([c for c in self.chars if c != char])
        return self.anchor(char), self.scene(char), self.scene(other)
