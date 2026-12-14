"""Template-matching baseline for aTrust "click the characters in order" CAPTCHAs.

Pipeline (see docs/click-captcha.md):

1. Detect the caption strip at the bottom of the image (bright rows).
2. Group caption glyph strokes; quoted glyphs (between quote marks) are the
   characters to click, in left-to-right order.
3. Match each caption glyph against the photo area with rotation and scale
   search (the scene copies are the same font, rotated and larger).

Experimental: the score is a template correlation, not a calibrated
probability. Use ``--min-confidence`` / the returned ``confidence`` to reject
uncertain answers and fall back to a human.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import cv2
import numpy as np

MIN_SCALE = 1.2
MAX_SCALE = 2.8
SCALE_STEP = 0.2
MAX_ANGLE = 25
ANGLE_STEP = 5
MIN_SCORE = 0.35
IMAGE_SUFFIXES = {".jpeg", ".jpg", ".png"}


def _components(mask: np.ndarray, min_px: int = 3) -> list[list[int]]:
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    boxes = []
    for i in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[i])
        if area >= min_px:
            boxes.append([x, y, x + w - 1, y + h - 1, area])
    return boxes


#: aTrust captions use a bottom strip of roughly 17% of the image height.
CAPTION_BAND_RATIO = 0.17
CAPTION_BAND_MIN_PX = 32
#: Observed gateways always ask for three characters, left to right.
REQUESTED_GLYPHS = 3


def caption_start(gray: np.ndarray) -> int:
    """First row of the bottom caption strip."""
    height = len(gray)
    band = max(CAPTION_BAND_MIN_PX, int(round(height * CAPTION_BAND_RATIO)))
    return max(0, height - band)


def _is_quote(box: list[int]) -> bool:
    """Return True for the tiny quote-tick strokes around prompted glyphs.

    Captions often render each requested character inside quotation marks.
    Each mark is two tiny vertical ticks (1-2 px wide, 5-6 px tall); if left
    in the component list they merge into the glyph group and expand its box
    left/right, contaminating the caption template crop.
    """
    width = box[2] - box[0] + 1
    height = box[3] - box[1] + 1
    return width <= 2 and height <= 6 and box[4] <= 8


def _group(parts: list[list[int]]) -> list[list[int]]:
    """Merge stacked stroke fragments into one glyph; never merge chain letters."""
    parts = [list(p) for p in parts]
    changed = True
    while changed:
        changed = False
        out: list[list[int]] = []
        for part in parts:
            for other in out:
                ox = max(0, min(part[2], other[2]) - max(part[0], other[0]) + 1)
                oy = max(0, min(part[3], other[3]) - max(part[1], other[1]) + 1)
                hx = max(0, max(part[0], other[0]) - min(part[2], other[2]) - 1)
                vy = max(0, max(part[1], other[1]) - min(part[3], other[3]) - 1)
                min_h = min(part[3] - part[1] + 1, other[3] - other[1] + 1)
                min_w = min(part[2] - part[0] + 1, other[2] - other[0] + 1)
                if (hx <= 2 and oy >= 0.5 * min_h) or (vy <= 4 and ox >= 0.5 * min_w):
                    other[0] = min(part[0], other[0])
                    other[1] = min(part[1], other[1])
                    other[2] = max(part[2], other[2])
                    other[3] = max(part[3], other[3])
                    other[4] += part[4]
                    changed = True
                    break
            else:
                out.append(part)
        parts = out
    return parts


def caption_templates(gray: np.ndarray, start: int) -> tuple[np.ndarray, list[list[int]]]:
    """Return the caption area and the requested glyph boxes, left to right.

    The caption reads "Click in order \"A\" \"B\" \"C\"" (or the Chinese
    equivalent). Instruction words are either narrower than a CJK glyph or merge
    into wide groups, so glyph-sized components in the caption are, from the
    right, exactly the requested characters in click order.
    """
    caption = gray[start:]
    mask = caption < 140
    # Drop quote ticks before grouping so they neither form nor merge into a
    # requested-glyph box.  The three requested glyphs are the rightmost
    # glyph-sized components in the caption.
    parts = [box for box in _components(mask) if not _is_quote(box)]
    groups = []
    for box in _group(parts):
        width = box[2] - box[0] + 1
        height = box[3] - box[1] + 1
        if 11 <= width <= 26 and 11 <= height <= 24 and box[4] >= 35:
            groups.append(box)
    groups.sort(key=lambda b: b[0])
    glyphs = groups[-REQUESTED_GLYPHS:]
    return caption, glyphs


def _match_template(
    scene: np.ndarray, template: np.ndarray, used: list[tuple[int, int]] | None = None
) -> tuple[float, int, int, float, int]:
    """Best correlation for one caption glyph: (score, cx, cy, scale, angle).

    ``used`` suppresses peaks that would reuse a location already assigned to
    another requested character.
    """
    best = (-9.0, 0, 0, 0.0, 0)
    for scale in np.arange(MIN_SCALE, MAX_SCALE + 1e-6, SCALE_STEP):
        height, width = template.shape
        resized = cv2.resize(
            template,
            (max(8, int(width * scale)), max(8, int(height * scale))),
            interpolation=cv2.INTER_LINEAR,
        )
        for angle in range(-MAX_ANGLE, MAX_ANGLE + 1, ANGLE_STEP):
            matrix = cv2.getRotationMatrix2D(
                (resized.shape[1] / 2, resized.shape[0] / 2), angle, 1.0
            )
            rotated = cv2.warpAffine(
                resized,
                matrix,
                (resized.shape[1], resized.shape[0]),
                borderValue=255,
            )
            if rotated.shape[0] >= scene.shape[0] or rotated.shape[1] >= scene.shape[1]:
                continue
            # Scene glyphs are bright; caption glyphs are dark.
            feature = (255.0 - rotated).astype(np.float32)
            result = cv2.matchTemplate(scene, feature, cv2.TM_CCOEFF_NORMED)
            for used_x, used_y in used or ():
                rx = int(used_x - rotated.shape[1] / 2)
                ry = int(used_y - rotated.shape[0] / 2)
                x0, x1 = max(0, rx - 12), min(result.shape[1], rx + 13)
                y0, y1 = max(0, ry - 12), min(result.shape[0], ry + 13)
                if x0 < x1 and y0 < y1:
                    result[y0:y1, x0:x1] = -1.0
            _, score, _, location = cv2.minMaxLoc(result)
            if score > best[0]:
                best = (
                    float(score),
                    location[0] + rotated.shape[1] // 2,
                    location[1] + rotated.shape[0] // 2,
                    float(scale),
                    angle,
                )
    return best


def solve_image(source) -> dict:
    """Solve one image (path or bytes) and return the answer payload."""
    if isinstance(source, (bytes, bytearray)):
        data = np.frombuffer(source, dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    else:
        image = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("could not decode image")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    start = caption_start(gray)
    if start <= 0 or start >= len(gray):
        raise ValueError("caption strip not found")
    caption, glyphs = caption_templates(gray, start)
    if not glyphs:
        raise ValueError("no quoted characters in the caption")

    scene = cv2.GaussianBlur(
        gray[:start].astype(np.float32), (3, 3), 0
    )
    coordinates = []
    scores = []
    details = []
    used: list[tuple[int, int]] = []
    for box in glyphs:
        template = caption[box[1] : box[3] + 1, box[0] : box[2] + 1]
        score, cx, cy, scale, angle = _match_template(scene, template, used)
        used.append((cx, cy))
        coordinates.append([cx, cy])
        scores.append(score)
        details.append({"score": round(score, 3), "scale": scale, "angle": angle})

    confidence = max(0.0, min(1.0, min(scores)))
    return {
        "coordinates": coordinates,
        "confidence": round(confidence, 3),
        "details": details,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("image", nargs="?", default="-", help="image path or - for stdin")
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=None,
        help="exit non-zero when the weakest match score is below this value "
        "(default: clickcaptcha/calibration.json, else 0)",
    )
    parser.add_argument(
        "--pretty", action="store_true", help="indent the JSON output"
    )
    args = parser.parse_args(argv)

    threshold = args.min_confidence
    if threshold is None:
        threshold = calibration_threshold()

    try:
        if args.image == "-":
            payload = solve_image(sys.stdin.buffer.read())
        else:
            payload = solve_image(args.image)
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"click solver: {exc}", file=sys.stderr)
        return 1

    if payload["confidence"] < threshold:
        print(
            f"click solver: confidence {payload['confidence']:.3f} < "
            f"{threshold:.3f}",
            file=sys.stderr,
        )
        return 1
    print(json.dumps(payload, indent=2 if args.pretty else None))
    return 0


def calibration_threshold() -> float:
    """Threshold produced by `python -m clickcaptcha.labeler` calibration, if any."""
    try:
        payload = json.loads((Path(__file__).with_name("calibration.json")).read_text())
        return float(payload.get("threshold", 0.0))
    except (OSError, ValueError):
        return 0.0


if __name__ == "__main__":
    raise SystemExit(main())
