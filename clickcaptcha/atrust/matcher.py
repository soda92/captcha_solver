"""aTrust 提示字形与候选框的模板/嵌入匹配，以及端到端求解入口。"""

from __future__ import annotations

import itertools
import math
from pathlib import Path

import cv2
import numpy as np

from clickcaptcha.backgrounds import DEFAULT_CLEAN_THRESHOLD
from clickcaptcha.labeler.geometry import (
    _iou,
    _is_duplicate_box,
    _point_in_box,
)
from clickcaptcha.solver import _match_template, caption_start, caption_templates

from .detector import MODELS_DIR, detect_boxes


LOCAL_PATCH = 56
LOCAL_PAD = 12
# 2026-12-20 校准：在 328 样本验证集上 0.15 的 exact 高于 0.25。
EMBEDDER_WEIGHT = 0.15
_EMBEDDER_CACHE: dict[str, object] = {}


def default_embedder_path() -> Path:
    return MODELS_DIR / "embedder_ft.pt"


def load_matching_embedder(path: Path | str | None = None):
    """加载用于候选字形打分的 fine-tuned embedder；缺失或依赖不全时返回 None。"""
    model_path = Path(path) if path else default_embedder_path()
    if not model_path.is_file():
        return None
    key = f"{model_path}:{model_path.stat().st_mtime_ns}"
    if key not in _EMBEDDER_CACHE:
        try:
            from clickcaptcha.embed_solver import load_embedder

            _EMBEDDER_CACHE.clear()
            _EMBEDDER_CACHE[key] = load_embedder(model_path)
        except Exception:  # noqa: BLE001 - 可选依赖
            return None
    return _EMBEDDER_CACHE.get(key)


def _local_match_score(
    blurred_scene: np.ndarray,
    template: np.ndarray,
    box: tuple[float, float, float, float],
) -> tuple[float, int, int]:
    x1, y1, x2, y2 = box
    height, width = blurred_scene.shape
    xa = max(0, int(x1) - LOCAL_PAD)
    ya = max(0, int(y1) - LOCAL_PAD)
    xb = min(width, int(x2) + LOCAL_PAD + 1)
    yb = min(height, int(y2) + LOCAL_PAD + 1)
    if xb - xa < LOCAL_PATCH:
        extra = LOCAL_PATCH - (xb - xa)
        xa = max(0, xa - extra // 2)
        xb = min(width, xb + extra // 2)
    if yb - ya < LOCAL_PATCH:
        extra = LOCAL_PATCH - (yb - ya)
        ya = max(0, ya - extra // 2)
        yb = min(height, yb + extra // 2)
    patch = blurred_scene[ya:yb, xa:xb]
    if patch.shape[0] < 8 or patch.shape[1] < 8:
        return -1.0, round((x1 + x2) / 2), round((y1 + y2) / 2)
    score, mx, my, _scale, _angle = _match_template(patch, template)
    return float(score), int(mx + xa), int(my + ya)


def _assignment_objective(similarity: np.ndarray, mode: str) -> np.ndarray:
    """按实验模式构造分配矩阵；默认保持原始分数求和。"""
    if mode == "row_z":
        mean = similarity.mean(axis=1, keepdims=True)
        std = np.maximum(similarity.std(axis=1, keepdims=True), 1e-6)
        return (similarity - mean) / std
    if mode == "row_norm":
        row_max = np.maximum(similarity.max(axis=1, keepdims=True), 1e-6)
        return similarity / row_max
    return similarity


def match_candidates(
    gray: np.ndarray,
    start: int,
    caption: np.ndarray,
    glyph_boxes: list[list[int]],
    candidate_boxes: list[tuple[float, float, float, float, float]],
    *,
    embedder=None,
    embedder_weight: float = EMBEDDER_WEIGHT,
    assignment_mode: str = "sum",
    image_bgr: np.ndarray | None = None,
    ocr=None,
    ocr_weight: float = 0.0,
) -> dict:
    """将提示字形与 YOLO 候选框匹配，并返回预测的中心点。"""
    if len(glyph_boxes) != 3:
        raise ValueError(f"expected 3 caption glyphs, got {len(glyph_boxes)}")
    if len(candidate_boxes) < 3:
        raise ValueError(f"detector found only {len(candidate_boxes)} candidates")
    scene = cv2.GaussianBlur(gray[:start].astype(np.float32), (3, 3), 0)
    centers = [
        (
            round((box[0] + box[2]) / 2),
            round((box[1] + box[3]) / 2),
            float(box[4]),
        )
        for box in candidate_boxes
    ]
    similarity = np.zeros((3, len(candidate_boxes)), dtype=np.float32)
    for prompt_index, glyph in enumerate(glyph_boxes):
        template = caption[glyph[1] : glyph[3] + 1, glyph[0] : glyph[2] + 1]
        for cand_index, box in enumerate(candidate_boxes):
            score, _mx, _my = _local_match_score(scene, template, box[:4])
            similarity[prompt_index, cand_index] = score
    if embedder is not None and embedder_weight:
        try:
            from clickcaptcha.embed_solver import _embed
            from clickcaptcha.trainer.real_data import _caption_crop, _scene_crop

            anchors = [_caption_crop(gray, start, glyph) for glyph in glyph_boxes]
            anchor_emb = _embed(embedder, anchors)
            candidate_emb = _embed(
                embedder,
                [_scene_crop(gray, [center[0], center[1]]) for center in centers],
            )
            similarity += embedder_weight * (anchor_emb @ candidate_emb.T)
        except Exception:  # noqa: BLE001 - 嵌入模型为可选增强
            pass

    if ocr is not None and ocr_weight and image_bgr is not None:
        try:
            ocr_similarity = ocr.score_matrix(
                image_bgr, gray, start, glyph_boxes, candidate_boxes
            )
            similarity += float(ocr_weight) * np.asarray(
                ocr_similarity, dtype=np.float32
            )
        except Exception:  # noqa: BLE001 - OCR 为可选增强，失败时回退现有匹配
            pass

    objective = _assignment_objective(similarity, assignment_mode)
    ranked = [
        (
            choice,
            sum(float(objective[i, choice[i]]) for i in range(3)),
        )
        for choice in itertools.permutations(range(len(candidate_boxes)), 3)
    ]
    best_choice, best_score = max(ranked, key=lambda item: item[1])
    coordinates = [[centers[j][0], centers[j][1]] for j in best_choice]
    point_confidences = [float(similarity[i, best_choice[i]]) for i in range(3)]
    confidence = min(point_confidences)
    point_row_margins = []
    for i in range(3):
        chosen = best_choice[i]
        others = [
            float(similarity[i, j]) for j in range(len(candidate_boxes)) if j != chosen
        ]
        runner_up = max(others) if others else float(similarity[i, chosen])
        point_row_margins.append(float(similarity[i, chosen]) - runner_up)
    point_assignment_margins = []
    for i in range(3):
        alternatives = [
            score for choice, score in ranked if choice[i] != best_choice[i]
        ]
        best_alternative = max(alternatives) if alternatives else best_score
        point_assignment_margins.append(best_score - best_alternative)
    chosen_boxes = [candidate_boxes[j][:4] for j in best_choice]
    conflicts = []
    for i in range(3):
        for j in range(i + 1, 3):
            box_i = chosen_boxes[i]
            box_j = chosen_boxes[j]
            point_i = centers[best_choice[i]]
            point_j = centers[best_choice[j]]
            if _is_duplicate_box(box_i, box_j, 0.1) or _iou(box_i, box_j) > 0.1:
                reason = "overlap"
            elif _point_in_box(point_i[0], point_i[1], box_j) or _point_in_box(
                point_j[0], point_j[1], box_i
            ):
                reason = "occupies"
            elif math.hypot(point_i[0] - point_j[0], point_i[1] - point_j[1]) < 8:
                reason = "close"
            else:
                continue
            conflicts.append({"points": [i + 1, j + 1], "reason": reason})
    top_candidates = []
    for i in range(3):
        full_order = sorted(
            range(len(candidate_boxes)),
            key=lambda j: -float(similarity[i, j]),
        )
        chosen_index = best_choice[i]
        order = [chosen_index] + [j for j in full_order if j != chosen_index][:2]
        top_candidates.append(
            [
                {
                    "index": int(j),
                    "score": round(float(similarity[i, j]), 3),
                    "box": [int(round(v)) for v in candidate_boxes[j][:4]],
                    "center": [int(centers[j][0]), int(centers[j][1])],
                }
                for j in order
            ]
        )
    return {
        "coordinates": coordinates,
        "confidence": round(max(0.0, confidence), 3),
        "candidates": len(candidate_boxes),
        "scores": [[round(float(v), 3) for v in row] for row in similarity],
        "assignments": list(best_choice),
        "point_confidences": [round(v, 3) for v in point_confidences],
        "point_row_margins": [round(v, 3) for v in point_row_margins],
        "point_assignment_margins": [round(v, 3) for v in point_assignment_margins],
        "conflicts": conflicts,
        "top_candidates": top_candidates,
    }


def solve_decoded_image(
    image: np.ndarray,
    model,
    *,
    conf: float = 0.15,
    imgsz: int = 416,
    device: str = "cpu",
    background_model=None,
    no_background: bool = False,
    clean_threshold: int = DEFAULT_CLEAN_THRESHOLD,
    embedder=None,
    embedder_weight: float = EMBEDDER_WEIGHT,
    no_embedder: bool = False,
    assignment_mode: str = "sum",
    ocr=None,
    ocr_weight: float = 0.0,
    no_ocr: bool = False,
) -> dict:
    """在已解码的 BGR 图像上运行完整的检测与匹配流水线。"""
    if not no_background:
        from clickcaptcha import backgrounds

        bg_model = (
            background_model
            if background_model is not None
            else backgrounds.load_default_background_model()
        )
        if bg_model is not None:
            image, _ = backgrounds.clean_image(
                image, bg_model, threshold=clean_threshold
            )
    if not no_embedder and embedder is None:
        embedder = load_matching_embedder()
    if not no_ocr and ocr_weight and ocr is None:
        from clickcaptcha.atrust.ocr import load_ocr_matcher

        ocr = load_ocr_matcher()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    start = caption_start(gray)
    caption, glyph_boxes = caption_templates(gray, start)
    scene = image[:start]
    boxes = detect_boxes(model, scene, conf=conf, imgsz=imgsz, device=device)
    result = match_candidates(
        gray,
        start,
        caption,
        glyph_boxes,
        boxes,
        embedder=embedder,
        embedder_weight=embedder_weight,
        assignment_mode=assignment_mode,
        image_bgr=image,
        ocr=ocr,
        ocr_weight=ocr_weight,
    )
    result["detector_boxes"] = len(boxes)
    return result


def solve_image_bytes(
    payload: bytes,
    model,
    **kwargs,
) -> dict:
    """解码内存中的图片字节并求解，避免服务端为每张验证码写临时文件。"""
    if not payload:
        raise ValueError("empty image")
    buffer = np.frombuffer(payload, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("could not decode image")
    return solve_decoded_image(image, model, **kwargs)


def solve_image(
    image_path: Path | str,
    model,
    *,
    conf: float = 0.15,
    imgsz: int = 416,
    device: str = "cpu",
    background_model=None,
    no_background: bool = False,
    clean_threshold: int = DEFAULT_CLEAN_THRESHOLD,
    embedder=None,
    embedder_weight: float = EMBEDDER_WEIGHT,
    no_embedder: bool = False,
    assignment_mode: str = "sum",
    ocr=None,
    ocr_weight: float = 0.0,
    no_ocr: bool = False,
) -> dict:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"could not decode image: {image_path}")
    return solve_decoded_image(
        image,
        model,
        conf=conf,
        imgsz=imgsz,
        device=device,
        background_model=background_model,
        no_background=no_background,
        clean_threshold=clean_threshold,
        embedder=embedder,
        embedder_weight=embedder_weight,
        no_embedder=no_embedder,
        assignment_mode=assignment_mode,
        ocr=ocr,
        ocr_weight=ocr_weight,
        no_ocr=no_ocr,
    )
