"""aTrust“按顺序点击字符”验证码的模板匹配基线。

流程（见 docs/click-captcha.md）：

1. 检测图像底部的字幕条（较亮的行）。
2. 合并字幕字形的笔画碎片；带引号的字形（引号之间的字符）就是需要点击的
   字符，按从左到右的顺序排列。
3. 对每个字幕字形在照片区域中进行旋转和缩放搜索匹配（场景中的副本使用
   相同字体，但经过旋转且更大）。

实验性说明：得分是模板相关性，并非经过校准的概率。可以使用
``--min-confidence`` / 返回的 ``confidence`` 拒绝不确定的答案，并转交人工处理。
"""

from __future__ import annotations

import argparse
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


#: aTrust 验证码底部字幕条约占图像高度的 17%。
CAPTION_BAND_RATIO = 0.17
CAPTION_BAND_MIN_PX = 32
#: 观察到的网关总是要求按从左到右顺序点击三个字符。
REQUESTED_GLYPHS = 3


def caption_start(gray: np.ndarray) -> int:
    """底部字幕条的第一行。"""
    height = len(gray)
    band = max(CAPTION_BAND_MIN_PX, int(round(height * CAPTION_BAND_RATIO)))
    return max(0, height - band)


def _is_quote(box: list[int]) -> bool:
    """对于提示字形周围的微小引号笔画返回 True。

    字幕通常会把每个需要点击的字符放在引号内。每个引号是两根细小的竖直短划
    （宽 1-2 像素，高 5-6 像素）；如果留在连通域列表中，它们会合并进字形组并
    把边界框向左右撑大，从而污染字幕模板的裁剪结果。
    """
    width = box[2] - box[0] + 1
    height = box[3] - box[1] + 1
    return width <= 2 and height <= 6 and box[4] <= 8


def _group(parts: list[list[int]]) -> list[list[int]]:
    """把上下堆叠的笔画碎片合并为一个字形；不要合并相邻的字符。"""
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


#: 三个待点击字形在字幕条中的归一化 x 区间（中英文提示词布局都覆盖）。
CAPTION_GLYPH_SLOTS = ((0.42, 0.55), (0.56, 0.70), (0.71, 0.86))


def _slot_caption_glyphs(caption: np.ndarray) -> list[list[int]] | None:
    """按三个固定槽位提取字幕字形，合并分离的竖笔/横笔碎片。"""
    height, width = caption.shape
    mask = caption < 140
    parts = []
    for box in _components(mask):
        box_width = box[2] - box[0] + 1
        box_height = box[3] - box[1] + 1
        if _is_quote(box) or (box_width <= 3 and box_height <= 6):
            continue
        # 字幕条上缘可能带入照片底部的细线（y<=4），不参与槽位合并。
        if box[3] < 6:
            continue
        parts.append(box)
    glyphs: list[list[int]] = []
    for lo, hi in CAPTION_GLYPH_SLOTS:
        xmin, xmax = lo * width, hi * width
        members = [
            box
            for box in parts
            if xmin <= (box[0] + box[2]) / 2.0 <= xmax
        ]
        if not members:
            return None
        x1 = min(box[0] for box in members)
        y1 = min(box[1] for box in members)
        x2 = max(box[2] for box in members)
        y2 = max(box[3] for box in members)
        area = sum(box[4] for box in members)
        box_width = x2 - x1 + 1
        box_height = y2 - y1 + 1
        if not (7 <= box_width <= 32 and 7 <= box_height <= 28):
            return None
        glyphs.append([x1, y1, x2, y2, area])
    return glyphs


def caption_templates(
    gray: np.ndarray, start: int
) -> tuple[np.ndarray, list[list[int]]]:
    """返回字幕区域以及需要点击的字形框，按从左到右排列。

    字幕内容形如“请依次点击 "A" "B" "C"”或对应的英文表述。待点击的三个字形
    位于字幕条右侧三个相对固定的槽位；优先按槽位合并笔画，兼容中文提示词
    中的“击”等字形词混入以及“川”等被拆成多段竖笔的情况。槽位缺失时回退到
    按右侧三个字形大小的连通域提取。
    """
    caption = gray[start:]
    glyphs = _slot_caption_glyphs(caption)
    if glyphs is not None:
        return caption, glyphs
    mask = caption < 140
    # 在合并连通域之前先丢弃引号短划，避免它们单独形成或合并进目标字形框。
    # 字幕中最右侧的三个字形大小的连通域就是需要点击的三个字符。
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
    """单个字幕字形的最佳相关性：(score, cx, cy, scale, angle)。

    ``used`` 用于抑制那些会重复使用已分配给其他目标字符位置的峰值。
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
            # 场景中的字形是亮色，字幕中的字形是暗色。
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
    """求解单张图像（路径或字节）并返回答案载荷。"""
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

    scene = cv2.GaussianBlur(gray[:start].astype(np.float32), (3, 3), 0)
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
    parser.add_argument(
        "image", nargs="?", default="-", help="image path or - for stdin"
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=None,
        help="exit non-zero when the weakest match score is below this value "
        "(default: clickcaptcha/calibration.json, else 0)",
    )
    parser.add_argument("--pretty", action="store_true", help="indent the JSON output")
    args = parser.parse_args(argv)

    threshold = args.min_confidence
    if threshold is None:
        threshold = calibration_threshold()

    try:
        if args.image == "-":
            payload = solve_image(sys.stdin.buffer.read())
        else:
            payload = solve_image(args.image)
    except Exception as exc:  # noqa: BLE001 - 命令行边界
        print(f"click solver: {exc}", file=sys.stderr)
        return 1

    if payload["confidence"] < threshold:
        print(
            f"click solver: confidence {payload['confidence']:.3f} < {threshold:.3f}",
            file=sys.stderr,
        )
        return 1
    print(json.dumps(payload, indent=2 if args.pretty else None))
    return 0


def calibration_threshold() -> float:
    """`python -m clickcaptcha.labeler` 校准产生的阈值（如果有）。"""
    try:
        payload = json.loads((Path(__file__).with_name("calibration.json")).read_text())
        return float(payload.get("threshold", 0.0))
    except (OSError, ValueError):
        return 0.0


if __name__ == "__main__":
    raise SystemExit(main())
