"""aTrust 端到端流水线评估：固定验证拆分、统计与报告格式。"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import cv2
import numpy as np

from clickcaptcha.backgrounds import DEFAULT_CLEAN_THRESHOLD
from clickcaptcha.labeler.store import load_index
from clickcaptcha.solver import caption_start, caption_templates

from .detector import default_model_path, detect_boxes, load_yolo
from .matcher import EMBEDDER_WEIGHT, load_matching_embedder, match_candidates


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
    ocr=None,
    ocr_weight: float = 0.0,
    no_ocr: bool = False,
) -> dict:
    model = load_yolo(model_path or default_model_path())
    if not no_embedder and embedder is None:
        embedder = load_matching_embedder()
    if not no_ocr and ocr_weight and ocr is None:
        from clickcaptcha.atrust.ocr import load_ocr_matcher

        ocr = load_ocr_matcher()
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
                image_bgr=image,
                ocr=ocr,
                ocr_weight=ocr_weight,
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
        )
        if candidate_counts
        else 0.0,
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
