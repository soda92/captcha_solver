"""评估 ddddocr 作为 aTrust 字形匹配辅助信号的可行性。

脚本在固定验证集上复用当前 YOLO 检测器与背景清理流程，提取：
- 底部提示区的 3 个提示字形
- 场景区域的 YOLO 候选字形框

然后用 ddddocr 对提示字形和候选字形做 OCR，比较不同候选字形预处理策略，统计
OCR 提示/候选匹配率，并评估把 OCR 匹配信号叠加到现有模板+嵌入相似度后的端到端效果。

这是隔离实验脚本，不会修改默认模型或生产代码。安装临时 OCR 依赖后运行：

    uv run --extra click --with ddddocr python scripts/eval_atrust_ocr.py \\
        --split val --limit 20
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import cv2
import numpy as np

from clickcaptcha.backgrounds import (
    DEFAULT_CLEAN_THRESHOLD,
    clean_image,
    load_default_background_model,
)
from clickcaptcha.pipeline import (
    EMBEDDER_WEIGHT,
    default_embedder_path,
    default_model_path,
    detect_boxes,
    load_matching_embedder,
    load_yolo,
    match_candidates,
    select_entries,
)
from clickcaptcha.solver import caption_start, caption_templates

DEFAULT_VARIANTS = (
    "binary_current",
    "soft_mask",
    "soft_mask_denoise",
    "gray_contrast",
)
CLEAN_FILL = 128


def primary_char(text: str) -> str:
    """取 OCR 输出的第一个有效字符；空输出返回空串。"""
    for char in text:
        if not char.isspace():
            return char
    return ""


def box_contains(box, point, pad: float = 2.0) -> bool:
    x, y = point
    x1, y1, x2, y2 = box[:4]
    return x1 - pad <= x <= x2 + pad and y1 - pad <= y <= y2 + pad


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
    variant: str,
) -> np.ndarray:
    """按指定预处理策略裁剪候选字形，输出黑字白底的灰度图。"""
    crop_bgr = _crop_box(image_bgr, box)
    if variant == "binary_current":
        crop_gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        # 背景清理把背景像素替换为固定灰度 128，偏离 128 的区域视为字形像素。
        mask = (np.abs(crop_gray.astype(np.int16) - CLEAN_FILL) > 12).astype(
            np.uint8
        ) * 255
        return _with_white_border(255 - mask)

    if variant in ("soft_mask", "soft_mask_denoise"):
        # 使用 RGB 最大通道差，避免彩色字形转灰度后对比度下降。
        diff = np.abs(
            crop_bgr.astype(np.int16) - np.array([CLEAN_FILL] * 3, dtype=np.int16)
        )
        residual = diff.max(axis=2).astype(np.float32)
        if variant == "soft_mask_denoise":
            # 只移除面积很小的噪点连通域，避免损伤中文复杂笔画。
            binary = (residual > 8).astype(np.uint8)
            count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
            cleaned = residual.copy()
            for label in range(1, count):
                if stats[label, cv2.CC_STAT_AREA] < 4:
                    cleaned[labels == label] = 0
            residual = cleaned
        high = max(float(np.percentile(residual, 95)), 1.0)
        alpha = np.clip(residual / high, 0.0, 1.0)
        glyph = (255.0 * (1.0 - alpha)).astype(np.uint8)
        return _with_white_border(glyph)

    if variant == "gray_contrast":
        crop_gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(2, 2))
        enhanced = clahe.apply(crop_gray)
        # 背景清理后的背景是 128 左右，反转后得到白底深色字形，再拉伸对比度。
        inverted = 255 - enhanced
        stretched = cv2.normalize(inverted, None, 0, 255, cv2.NORM_MINMAX)
        return _with_white_border(stretched)

    raise ValueError(f"unknown candidate preprocess variant: {variant}")


def rotate_image(image: np.ndarray, angle: float) -> np.ndarray:
    if angle == 0:
        return image
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    return cv2.warpAffine(image, matrix, (width, height), borderValue=255)


def assign_from_scores(scores, boxes):
    """根据 3×N 分数矩阵枚举有序三元组，返回选中框的中心坐标。"""
    best_choice = max(
        itertools.permutations(range(len(boxes)), 3),
        key=lambda choice: sum(float(scores[i, choice[i]]) for i in range(3)),
    )
    return [
        [
            round((boxes[index][0] + boxes[index][2]) / 2),
            round((boxes[index][1] + boxes[index][3]) / 2),
        ]
        for index in best_choice
    ]


def evaluate_ocr(args) -> dict:
    try:
        import ddddocr
    except ImportError as exc:
        raise SystemExit(
            "未安装 ddddocr。请使用：\n"
            "  uv run --extra click --with ddddocr python scripts/eval_atrust_ocr.py"
        ) from exc

    ocr = ddddocr.DdddOcr(ocr=True, show_ad=False)
    rotations = [float(angle) for angle in args.rotations.split(",") if angle.strip()]
    ocr_weights = [
        float(weight) for weight in args.ocr_weights.split(",") if weight.strip()
    ]
    variants = [name.strip() for name in args.variants.split(",") if name.strip()]
    unknown = [name for name in variants if name not in DEFAULT_VARIANTS]
    if unknown:
        raise SystemExit(f"未知预处理策略：{unknown}")

    entries = select_entries(
        args.samples,
        args.provider,
        split=args.split,
        val_fraction=args.val_fraction,
    )
    if args.limit:
        entries = entries[: args.limit]

    detector = load_yolo(args.model or default_model_path())
    embedder = load_matching_embedder(args.embedder or default_embedder_path())
    background_model = load_default_background_model()

    tolerance = float(args.tolerance)
    baseline_exact = 0
    baseline_point_correct = 0
    point_total = 0
    errors: list[float] = []
    prompt_total = 0
    prompt_nonempty = 0
    prompt_samples: list[dict] = []
    target_total = 0
    target_detected = 0
    evaluated = 0
    failures = 0

    variant_metrics = {
        variant: {
            "target_ocr_match": 0,
            "target_ocr_angles": 0,
            "distractor_total": 0,
            "distractor_ocr_match": 0,
            "hybrid": {
                weight: {"exact": 0, "point_correct": 0, "errors": []}
                for weight in ocr_weights
            },
        }
        for variant in variants
    }

    for entry in entries:
        path = Path(entry["_file"])
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            failures += 1
            continue
        if background_model is not None:
            image, _ = clean_image(
                image, background_model, threshold=DEFAULT_CLEAN_THRESHOLD
            )
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        start = int(entry.get("photo_start") or caption_start(gray))
        if start <= 0 or start >= len(gray):
            start = caption_start(gray)
        if start <= 0 or start >= len(gray):
            failures += 1
            continue

        caption, glyph_boxes = caption_templates(gray, start)
        if len(glyph_boxes) != 3:
            failures += 1
            continue
        boxes = detect_boxes(detector, image[:start], conf=0.15, imgsz=416)
        if len(boxes) < 3:
            failures += 1
            continue

        expected = entry.get("points") or []
        try:
            base = match_candidates(
                gray,
                start,
                caption,
                glyph_boxes,
                boxes,
                embedder=embedder,
                embedder_weight=args.embedder_weight,
            )
        except Exception:  # noqa: BLE001 - 与当前评估流程保持一致
            failures += 1
            continue

        prompt_texts = []
        prompt_chars = []
        for glyph in glyph_boxes:
            prompt_total += 1
            text = classify(ocr, prepare_prompt_crop(gray, start, glyph))
            char = primary_char(text)
            if char:
                prompt_nonempty += 1
            prompt_texts.append(text)
            prompt_chars.append(char)

        base_scores = np.asarray(base["scores"], dtype=np.float32)
        predicted = base["coordinates"]
        valid_entry = len(expected) == 3 and len(predicted) == 3
        if valid_entry:
            evaluated += 1
            distances = [
                float(math.hypot(p[0] - q[0], p[1] - q[1]))
                for p, q in zip(predicted, expected)
            ]
            errors.extend(distances)
            point_total += len(expected)
            baseline_point_correct += sum(
                distance <= tolerance for distance in distances
            )
            if all(distance <= tolerance for distance in distances):
                baseline_exact += 1
            target_total += len(expected)

        box_centers = [
            ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0) for box in boxes
        ]
        target_indices = []
        for point in expected:
            target_indices.append(
                next(
                    (
                        index
                        for index, box in enumerate(boxes)
                        if box_contains(box, point)
                    ),
                    None,
                )
            )
        if valid_entry:
            target_detected += sum(index is not None for index in target_indices)

        sample_scores: dict[str, list] = {}
        for variant in variants:
            metrics = variant_metrics[variant]
            candidate_outputs = []
            for box in boxes:
                crop = prepare_candidate_crop(image, box, variant)
                outputs = [
                    classify(ocr, rotate_image(crop, angle)) for angle in rotations
                ]
                candidate_outputs.append(outputs)

            # OCR 匹配矩阵：每个角度只要命中提示字符就计 1 分，归一化到 0..1。
            ocr_scores = np.zeros((3, len(boxes)), dtype=np.float32)
            for i, prompt_char in enumerate(prompt_chars):
                if not prompt_char:
                    continue
                for j, outputs in enumerate(candidate_outputs):
                    hits = sum(
                        primary_char(output) == prompt_char for output in outputs
                    )
                    ocr_scores[i, j] = hits / max(1, len(outputs))
            sample_scores[variant] = ocr_scores.round(3).tolist()

            if not valid_entry:
                continue

            for weight in ocr_weights:
                hybrid_scores = base_scores + weight * ocr_scores
                hybrid_points = assign_from_scores(hybrid_scores, boxes)
                hybrid_distances = [
                    float(math.hypot(p[0] - q[0], p[1] - q[1]))
                    for p, q in zip(hybrid_points, expected)
                ]
                metrics["hybrid"][weight]["errors"].extend(hybrid_distances)
                metrics["hybrid"][weight]["point_correct"] += sum(
                    distance <= tolerance for distance in hybrid_distances
                )
                if all(distance <= tolerance for distance in hybrid_distances):
                    metrics["hybrid"][weight]["exact"] += 1

            for i, target_index in enumerate(target_indices):
                if target_index is None:
                    continue
                metrics["target_ocr_angles"] += sum(
                    primary_char(output) == prompt_chars[i]
                    for output in candidate_outputs[target_index]
                )
                if any(
                    primary_char(output) == prompt_chars[i]
                    for output in candidate_outputs[target_index]
                ):
                    metrics["target_ocr_match"] += 1
                for index in range(len(boxes)):
                    if index == target_index:
                        continue
                    metrics["distractor_total"] += 1
                    if any(
                        primary_char(output) == prompt_chars[i]
                        for output in candidate_outputs[index]
                    ):
                        metrics["distractor_ocr_match"] += 1

        if valid_entry and len(prompt_samples) < args.num_samples:
            prompt_samples.append(
                {
                    "file": path.name,
                    "prompts": prompt_texts,
                    "prompt_chars": prompt_chars,
                    "baseline": predicted,
                    "expected": expected,
                    "target_indices": target_indices,
                    "box_centers": box_centers,
                    "ocr_scores": sample_scores,
                }
            )

    def summarize_variant(variant: str) -> dict:
        metrics = variant_metrics[variant]
        hybrid = []
        for weight in ocr_weights:
            item = metrics["hybrid"][weight]
            hybrid.append(
                {
                    "weight": weight,
                    "exact": item["exact"],
                    "exact_rate": round(item["exact"] / max(1, evaluated), 4),
                    "point_correct": item["point_correct"],
                    "point_accuracy": round(
                        item["point_correct"] / max(1, point_total), 4
                    ),
                    "median_error_px": round(
                        float(np.median(item["errors"])) if item["errors"] else 0.0, 1
                    ),
                }
            )
        return {
            "ocr": {
                "target_detected": target_detected,
                "target_ocr_match": metrics["target_ocr_match"],
                "target_ocr_match_rate": round(
                    metrics["target_ocr_match"] / max(1, target_detected), 4
                ),
                "target_ocr_angle_hit_rate": round(
                    metrics["target_ocr_angles"]
                    / max(1, target_detected * len(rotations)),
                    4,
                ),
                "distractor_total": metrics["distractor_total"],
                "distractor_ocr_match": metrics["distractor_ocr_match"],
                "distractor_ocr_match_rate": round(
                    metrics["distractor_ocr_match"]
                    / max(1, metrics["distractor_total"]),
                    4,
                ),
            },
            "hybrid": hybrid,
        }

    return {
        "images": len(entries),
        "evaluated": evaluated,
        "failures": failures,
        "baseline": {
            "exact": baseline_exact,
            "exact_rate": round(baseline_exact / max(1, evaluated), 4),
            "point_correct": baseline_point_correct,
            "point_accuracy": round(baseline_point_correct / max(1, point_total), 4),
            "median_error_px": round(float(np.median(errors)) if errors else 0.0, 1),
        },
        "prompt_ocr": {
            "prompt_total": prompt_total,
            "prompt_nonempty": prompt_nonempty,
            "prompt_nonempty_rate": round(prompt_nonempty / max(1, prompt_total), 4),
        },
        "variants": {variant: summarize_variant(variant) for variant in variants},
        "samples": prompt_samples,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--samples", type=Path, default=Path("datasets"))
    parser.add_argument("--provider", default="atrust")
    parser.add_argument("--split", choices=("train", "val", "all"), default="val")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--tolerance", type=float, default=15.0)
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--embedder", type=Path, default=None)
    parser.add_argument("--embedder-weight", type=float, default=EMBEDDER_WEIGHT)
    parser.add_argument(
        "--rotations",
        default="-20,-10,0,10,20",
        help="候选字形 OCR 搜索使用的旋转角度（逗号分隔）",
    )
    parser.add_argument(
        "--ocr-weights",
        default="0.1,0.2,0.5,1.0",
        help="OCR 匹配分数叠加权重（逗号分隔）",
    )
    parser.add_argument(
        "--variants",
        default=",".join(DEFAULT_VARIANTS),
        help="候选字形预处理策略（逗号分隔）",
    )
    parser.add_argument("--num-samples", type=int, default=3)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    report = evaluate_ocr(args)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(
            f"images={report['images']} evaluated={report['evaluated']} "
            f"failures={report['failures']}"
        )
        print("baseline:", report["baseline"])
        print("prompt_ocr:", report["prompt_ocr"])
        for variant, data in report["variants"].items():
            print(f"variant {variant}:")
            print("  ocr:", data["ocr"])
            for row in data["hybrid"]:
                print("  hybrid:", row)
        print("samples:")
        for sample in report["samples"]:
            print(" ", sample["file"], sample["prompts"], sample["prompt_chars"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
