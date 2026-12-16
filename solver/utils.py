"""Image preprocessing shared by all text CAPTCHA solvers.

Neural networks expect every input tensor to have exactly the same shape, but
captured CAPTCHA images vary in size and contain coloured/anti-aliased pixels.
``ImgUtil.preprocess`` normalises an image in four steps:

1. Convert to grayscale (one channel instead of three).
2. Binarise to pure black/white using a threshold near the dominant
   background brightness. Text becomes black (0), background becomes white.
3. Scale to the target height while preserving the aspect ratio.
4. Paste (or squash) the result onto a white canvas of the target width.
"""

from PIL import Image


class ImgUtil:
    """Turn an arbitrary CAPTCHA image into a fixed-size grayscale image."""

    def __init__(self, img_size=(100, 32)):
        # (width, height) — note this differs from PyTorch's (height, width)
        # convention; the resize code below unpacks it explicitly.
        self.img_size = img_size  # (W, H)

    def preprocess(self, img_path):
        """Return a ``PIL.Image`` of mode ``"L"`` sized ``self.img_size``.

        ``img_path`` may be a filesystem path or any file-like object (for
        example ``io.BytesIO`` from HTTP request bytes).
        """
        # --- Step 1: grayscale ---
        # Pixels are now 0 (black) .. 255 (white).
        if hasattr(img_path, "read"):
            img = Image.open(img_path).convert("L")
        else:
            img = Image.open(str(img_path)).convert("L")

        # --- Step 2: binary threshold ---
        # The histogram counts how many pixels have each brightness. The most
        # common brightness is assumed to be the background colour. Pixels
        # darker than that (minus a small margin) are treated as text.
        hist = img.histogram()
        bg_color = hist.index(max(hist))
        threshold = max(bg_color - 10, 50)

        # 255 = white background, 0 = black foreground/text.
        img = img.point(lambda p: 255 if p > threshold else 0)

        # --- Step 3: resize to target height, preserving aspect ratio ---
        target_w, target_h = self.img_size
        w, h = img.size

        scale = target_h / h
        new_w = int(w * scale)
        new_h = target_h

        # NEAREST keeps the binarised edges crisp while resizing.
        img = img.resize((new_w, new_h), Image.Resampling.NEAREST)

        # --- Step 4: place on a white canvas of the exact target width ---
        new_img = Image.new("L", (target_w, target_h), 255)

        if new_w > target_w:
            # Too wide: squash horizontally to fit (rare for portrait captchas).
            img = img.resize((target_w, target_h), Image.Resampling.NEAREST)
            new_img.paste(img, (0, 0))
        else:
            # Otherwise centre horizontally and pad the sides with white.
            x_pad = (target_w - new_w) // 2
            new_img.paste(img, (x_pad, 0))

        return new_img
