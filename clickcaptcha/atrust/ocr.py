"""可选 OCR 辅助匹配后端（基于 ddddocr）。

该模块把底部提示字形与场景候选字形各自裁剪出来，使用 ddddocr 识别后在多角度
旋转上统计提示字与候选字的匹配率，生成 3×N 的附加匹配分数矩阵。默认流水线不会
导入或加载 ddddocr；只有显式设置 OCR 权重时才会启用。
"""

from __future__ import annotations


import cv2
import numpy as np

DEFAULT_OCR_WEIGHT = 0.5
DEFAULT_OCR_ROTATIONS = (-20.0, -10.0, 0.0, 10.0, 20.0)
CLEAN_FILL = 128
_OCR_MATCHER_CACHE: dict[tuple, DdddOcrMatcher] = {}


def primary_char(text: str) -> str:
    """取 OCR 输出的第一个非空白字符；空输出返回空串。"""
    for char in text:
        if not char.isspace():
            return char
    return ""


def encode_png(image: np.ndarray) -> bytes:
    ok, buffer = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("PNG 编码失败")
    return buffer.tobytes()


def classify(ocr, image: np.ndarray) -> str:
    return ocr.classification(encode_png(image))


def prepare_prompt_crop(gray: np.ndarray, start: int, box: list[int]) -> np.ndarray:
    """裁剪底部提示字形并放大，保持白底黑字便于 OCR。"""
    x0, y0, x1, y1 = box[0], box[1], box[2], box[3]
    crop = gray[start + y0 : start + y1 + 1, x0 : x1 + 1]
    return cv2.resize(crop, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)


def _crop_box(
    image_bgr: np.ndarray, box: tuple[float, float, float, float, float]
) -> np.ndarray:
    height, width = image_bgr.shape[:2]
    x1, y1, x2, y2 = (int(round(value)) for value in box[:4])
    x1 = max(0, min(width - 1, x1))
    y1 = max(0, min(height - 1, y1))
    x2 = max(x1, min(width - 1, x2))
    y2 = max(y1, min(height - 1, y2))
    return image_bgr[y1 : y2 + 1, x1 : x2 + 1]


def _with_white_border(image: np.ndarray, pad: int = 8) -> np.ndarray:
    return cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)


def prepare_candidate_crop(
    image_bgr: np.ndarray,
    box: tuple[float, float, float, float, float],
) -> np.ndarray:
    """用 RGB 背景残差生成连续软字形掩码（黑字白底）。

    背景清理把背景像素替换为固定值 128；对三个通道分别取最大差值再做
    percentile 归一化，既保留彩色字形，也避免硬二值化损伤抗锯齿边缘。
    """
    crop_bgr = _crop_box(image_bgr, box)
    diff = np.abs(
        crop_bgr.astype(np.int16) - np.array([CLEAN_FILL] * 3, dtype=np.int16)
    )
    residual = diff.max(axis=2).astype(np.float32)
    high = max(float(np.percentile(residual, 95)), 1.0)
    alpha = np.clip(residual / high, 0.0, 1.0)
    glyph = (255.0 * (1.0 - alpha)).astype(np.uint8)
    return _with_white_border(glyph)


def rotate_image(image: np.ndarray, angle: float) -> np.ndarray:
    if angle == 0:
        return image
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    return cv2.warpAffine(image, matrix, (width, height), borderValue=255)


class DdddOcrMatcher:
    """使用 ddddocr 识别提示字形与候选字形并生成匹配分数矩阵。"""

    def __init__(
        self,
        rotations: tuple[float, ...] = DEFAULT_OCR_ROTATIONS,
        variant: str = "soft_mask",
    ):
        try:
            import ddddocr
        except ImportError as exc:
            raise RuntimeError(
                "ddddocr 未安装；启用 OCR 辅助匹配前请先安装 ddddocr，"
                "例如 `uv pip install ddddocr` 或 `uv run --with ddddocr ...`"
            ) from exc
        if variant != "soft_mask":
            raise ValueError(f"不支持的 OCR 预处理策略：{variant}")
        self.ocr = ddddocr.DdddOcr(ocr=True, show_ad=False)
        self.rotations = tuple(float(value) for value in rotations)
        self.variant = variant

    def score_matrix(
        self,
        image_bgr: np.ndarray,
        gray: np.ndarray,
        start: int,
        glyph_boxes: list[list[int]],
        candidate_boxes: list[tuple[float, float, float, float, float]],
    ) -> np.ndarray:
        if len(glyph_boxes) != 3:
            raise ValueError(f"expected 3 caption glyphs, got {len(glyph_boxes)}")
        prompt_chars = [
            primary_char(classify(self.ocr, prepare_prompt_crop(gray, start, glyph)))
            for glyph in glyph_boxes
        ]
        candidate_outputs = []
        for box in candidate_boxes:
            crop = prepare_candidate_crop(image_bgr, box)
            candidate_outputs.append(
                [
                    classify(self.ocr, rotate_image(crop, angle))
                    for angle in self.rotations
                ]
            )
        scores = np.zeros((3, len(candidate_boxes)), dtype=np.float32)
        for prompt_index, prompt_char in enumerate(prompt_chars):
            if not prompt_char:
                continue
            for candidate_index, outputs in enumerate(candidate_outputs):
                hits = sum(primary_char(output) == prompt_char for output in outputs)
                scores[prompt_index, candidate_index] = hits / max(1, len(outputs))
        return scores


def clear_ocr_cache() -> None:
    _OCR_MATCHER_CACHE.clear()


def load_ocr_matcher(
    rotations: tuple[float, ...] = DEFAULT_OCR_ROTATIONS,
    variant: str = "soft_mask",
) -> DdddOcrMatcher:
    """按需加载并缓存 ddddocr 匹配器。"""
    key = (tuple(float(value) for value in rotations), variant)
    if key not in _OCR_MATCHER_CACHE:
        _OCR_MATCHER_CACHE[key] = DdddOcrMatcher(rotations=rotations, variant=variant)
    return _OCR_MATCHER_CACHE[key]
