"""端到端 aTrust 评估：YOLO 字形检测器 + 模板匹配。

YOLO 检测器给出场景中的字形候选框；校正后的字幕条中每个提示字形都会用现有
的旋转/缩放模板匹配器，与每个候选框周围的局部场景进行匹配，再按提示顺序取
最优的一一对应关系，得到预测的点击中心。

    python -m clickcaptcha.pipeline --evaluate --provider atrust --split val

这里评估的是整条流水线，而不仅仅是检测器 mAP：候选召回率、匹配点准确率、
精确点击准确率和定位误差。
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import cv2
import numpy as np

from clickcaptcha.backgrounds import DEFAULT_CLEAN_THRESHOLD
from clickcaptcha.labeler.config import default_samples
from clickcaptcha.labeler.geometry import (
    _iou,
    _is_duplicate_box,
    _point_in_box,
    dedupe_detection_boxes,
)
from clickcaptcha.labeler.store import load_index
from clickcaptcha.solver import _match_template, caption_start, caption_templates

MODELS_DIR = Path(__file__).resolve().parent / "models"
LOCAL_PATCH = 56
LOCAL_PAD = 12
EMBEDDER_WEIGHT = 0.25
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


def default_model_path() -> Path:
    for name in ("atrust_yolo.pt", "atrust_yolo_smoke2.pt"):
        path = MODELS_DIR / name
        if path.is_file():
            return path
    return MODELS_DIR / "atrust_yolo_smoke2.pt"


def load_yolo(path: Path | str):
    try:
        from ultralytics import YOLO
    except ImportError as exc:  # pragma: no cover - 可选依赖
        raise RuntimeError(
            "ultralytics not installed; install it or use the existing model"
        ) from exc
    if not Path(path).is_file():
        raise FileNotFoundError(f"YOLO model not found: {path}")
    return YOLO(str(path))


def detect_boxes(
    model,
    scene_bgr: np.ndarray,
    *,
    conf: float = 0.15,
    iou: float = 0.5,
    imgsz: int = 416,
    device: str = "cpu",
    max_candidates: int = 6,
) -> list[tuple[float, float, float, float, float]]:
    """在场景裁剪图上运行 YOLO；去重后返回 [(x1, y1, x2, y2, confidence)]。"""
    if scene_bgr.size == 0:
        return []
    result = model.predict(
        scene_bgr,
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        device=device,
        verbose=False,
    )[0]
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []
    xyxy = boxes.xyxy.cpu().numpy()
    scores = boxes.conf.cpu().numpy()
    ordered = [
        (
            float(x1),
            float(y1),
            float(x2),
            float(y2),
            float(score),
        )
        for (x1, y1, x2, y2), score in zip(xyxy, scores)
    ]
    return dedupe_detection_boxes(ordered, max_boxes=max_candidates)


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

            anchors = [
                _caption_crop(gray, start, glyph) for glyph in glyph_boxes
            ]
            anchor_emb = _embed(embedder, anchors)
            candidate_emb = _embed(
                embedder,
                [_scene_crop(gray, [center[0], center[1]]) for center in centers],
            )
            similarity += embedder_weight * (anchor_emb @ candidate_emb.T)
        except Exception:  # noqa: BLE001 - 嵌入模型为可选增强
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
    point_confidences = [
        float(similarity[i, best_choice[i]]) for i in range(3)
    ]
    confidence = min(point_confidences)
    point_row_margins = []
    for i in range(3):
        chosen = best_choice[i]
        others = [
            float(similarity[i, j])
            for j in range(len(candidate_boxes))
            if j != chosen
        ]
        runner_up = max(others) if others else float(similarity[i, chosen])
        point_row_margins.append(float(similarity[i, chosen]) - runner_up)
    point_assignment_margins = []
    for i in range(3):
        alternatives = [
            score
            for choice, score in ranked
            if choice[i] != best_choice[i]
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
        order = [chosen_index] + [
            j for j in full_order if j != chosen_index
        ][:2]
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
        "point_assignment_margins": [
            round(v, 3) for v in point_assignment_margins
        ],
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
    )


def _val_member(entry: dict, val_fraction: float) -> bool:
    sha = str(entry.get("image_sha256") or "")
    bucket = int(hashlib.sha1(sha.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return bucket < val_fraction


def select_entries(
    samples_root: Path,
    provider: str,
    *,
    split: str = "val",
    val_fraction: float = 0.2,
) -> list[dict]:
    entries = [
        entry
        for entry in load_index(samples_root, provider)
        if (entry.get("kind") or "click") == "click"
        and entry.get("_file")
        and entry.get("points")
    ]
    if split == "all":
        return entries
    if split not in ("train", "val"):
        raise ValueError("split must be train, val or all")
    result = []
    for entry in entries:
        is_val = _val_member(entry, val_fraction)
        if (split == "val" and is_val) or (split == "train" and not is_val):
            result.append(entry)
    return result


def evaluate_pipeline(
    samples_root: Path,
    provider: str = "atrust",
    *,
    model_path: Path | str | None = None,
    split: str = "val",
    val_fraction: float = 0.2,
    conf: float = 0.15,
    imgsz: int = 416,
    device: str = "cpu",
    tolerance: float = 15.0,
    background_model=None,
    no_background: bool = False,
    clean_threshold: int = DEFAULT_CLEAN_THRESHOLD,
    embedder=None,
    embedder_weight: float = EMBEDDER_WEIGHT,
    no_embedder: bool = False,
    assignment_mode: str = "sum",
) -> dict:
    model = load_yolo(model_path or default_model_path())
    if not no_embedder and embedder is None:
        embedder = load_matching_embedder()
    bg_model = None
    if not no_background:
        from clickcaptcha import backgrounds

        bg_model = (
            background_model
            if background_model is not None
            else backgrounds.load_default_background_model()
        )
    entries = select_entries(
        samples_root,
        provider,
        split=split,
        val_fraction=val_fraction,
    )
    exact = 0
    failures = 0
    errors: list[float] = []
    point_correct = 0
    point_total = 0
    detector_hits = 0
    detector_total = 0
    candidate_counts: list[int] = []
    exact_six_counts = 0
    evaluated = 0
    for entry in entries:
        path = Path(entry["_file"])
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            failures += 1
            continue
        if bg_model is not None:
            from clickcaptcha import backgrounds

            image, _ = backgrounds.clean_image(
                image, bg_model, threshold=clean_threshold
            )
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        start = int(entry.get("photo_start") or caption_start(gray))
        if start <= 0 or start >= len(gray):
            start = caption_start(gray)
        if start <= 0 or start >= len(gray):
            failures += 1
            continue
        caption, glyph_boxes = caption_templates(gray, start)
        expected = entry.get("points") or []
        try:
            boxes = detect_boxes(
                model,
                image[:start],
                conf=conf,
                imgsz=imgsz,
                device=device,
            )
        except Exception:  # noqa: BLE001 - 推理边界
            failures += 1
            continue
        candidate_counts.append(len(boxes))
        if len(boxes) == 6:
            exact_six_counts += 1
        centers = [((box[0] + box[2]) / 2, (box[1] + box[3]) / 2) for box in boxes]
        for point in expected:
            detector_total += 1
            if any(
                (point[0] - cx) ** 2 + (point[1] - cy) ** 2 <= tolerance**2
                for cx, cy in centers
            ):
                detector_hits += 1
        try:
            result = match_candidates(
                gray,
                start,
                caption,
                glyph_boxes,
                boxes,
                embedder=embedder,
                embedder_weight=embedder_weight,
                assignment_mode=assignment_mode,
            )
        except Exception:  # noqa: BLE001 - 字幕/匹配器失败
            failures += 1
            continue
        predicted = result["coordinates"]
        if len(predicted) != len(expected):
            failures += 1
            continue
        evaluated += 1
        distances = [
            float(math.hypot(p[0] - q[0], p[1] - q[1]))
            for p, q in zip(predicted, expected)
        ]
        errors.extend(distances)
        point_total += len(expected)
        point_correct += sum(distance <= tolerance for distance in distances)
        if distances and all(distance <= tolerance for distance in distances):
            exact += 1
    images = len(entries)
    return {
        "split": split,
        "images": images,
        "evaluated": evaluated,
        "failures": failures,
        "tolerance_px": tolerance,
        "detector_conf": conf,
        "detector_imgsz": imgsz,
        "detector_target_hits": detector_hits,
        "detector_target_total": detector_total,
        "detector_recall": round(detector_hits / max(1, detector_total), 4),
        "candidates_avg": round(
            float(np.mean(candidate_counts)) if candidate_counts else 0.0, 2
        ),
        "candidates_max": int(max(candidate_counts)) if candidate_counts else 0,
        "candidates_exact_six": exact_six_counts,
        "candidates_exact_six_rate": round(
            exact_six_counts / max(1, len(candidate_counts)), 4
        ) if candidate_counts else 0.0,
        "point_correct": point_correct,
        "point_total": point_total,
        "point_accuracy": round(point_correct / max(1, point_total), 4),
        "exact": exact,
        "exact_rate": round(exact / max(1, images), 4),
        "mean_error_px": round(float(np.mean(errors)) if errors else 0.0, 1),
        "median_error_px": round(float(np.median(errors)) if errors else 0.0, 1),
    }


def format_report(result: dict) -> str:
    return "\n".join(
        [
            (
                f"YOLO pipeline: {result['split']} split, "
                f"{result['images']} images, {result['evaluated']} evaluated, "
                f"{result['failures']} failures"
            ),
            (
                f"detector (conf {result['detector_conf']}, "
                f"imgsz {result['detector_imgsz']}): target recall "
                f"{result['detector_recall'] * 100:.1f}% "
                f"({result['detector_target_hits']}/"
                f"{result['detector_target_total']} targets within "
                f"{result['tolerance_px']:g}px), candidates avg "
                f"{result['candidates_avg']} / max {result['candidates_max']}, "
                f"exactly 6: {result.get('candidates_exact_six_rate', 0.0) * 100:.1f}%"
            ),
            (
                f"matching: point accuracy "
                f"{result['point_accuracy'] * 100:.1f}% "
                f"({result['point_correct']}/{result['point_total']}), "
                f"exact {result['exact']}/{result['images']} "
                f"({result['exact_rate'] * 100:.1f}%)"
            ),
            (
                f"error: mean {result['mean_error_px']}px, "
                f"median {result['median_error_px']}px "
                f"(tolerance {result['tolerance_px']:g}px)"
            ),
        ]
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--samples", type=Path, default=default_samples())
    parser.add_argument("--provider", default="atrust")
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--split", choices=("train", "val", "all"), default="val")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--conf", type=float, default=0.15)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--tolerance", type=float, default=15.0)
    parser.add_argument("--background-model", type=Path, default=None)
    parser.add_argument("--no-background", action="store_true")
    parser.add_argument(
        "--clean-threshold", type=int, default=DEFAULT_CLEAN_THRESHOLD
    )
    parser.add_argument("--no-embedder", action="store_true")
    parser.add_argument("--embedder-weight", type=float, default=EMBEDDER_WEIGHT)
    parser.add_argument(
        "--assignment-mode",
        choices=("sum", "row_z", "row_norm"),
        default="sum",
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if not args.evaluate:
        parser.print_help()
        return 1
    bg_model = None
    if args.background_model is not None:
        from clickcaptcha.backgrounds import load_background_model

        bg_model = load_background_model(args.background_model)
    result = evaluate_pipeline(
        args.samples,
        args.provider,
        model_path=args.model,
        split=args.split,
        val_fraction=args.val_fraction,
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        tolerance=args.tolerance,
        background_model=bg_model,
        no_background=args.no_background,
        clean_threshold=args.clean_threshold,
        embedder_weight=args.embedder_weight,
        no_embedder=args.no_embedder,
        assignment_mode=args.assignment_mode,
    )
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(format_report(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
