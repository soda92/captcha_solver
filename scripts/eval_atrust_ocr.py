"""评估 ddddocr 作为 aTrust 字形匹配辅助信号的可行性。

脚本在固定验证集上复用当前 YOLO 检测器与背景清理流程，提取：
- 底部提示区的 3 个提示字形
- 场景区域的 YOLO 候选字形框

然后用 ddddocr 对提示字形和候选字形做 OCR，统计 OCR 提示/候选匹配率，并评估把 OCR
匹配信号叠加到现有模板+嵌入相似度后的端到端效果。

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


def prepare_candidate_crop(
    clean_gray: np.ndarray, box: tuple[float, float, float, float, float]
) -> np.ndarray:
    """从背景清理后的图中裁出候选字形，转成黑字白底并加白边。"""
    height, width = clean_gray.shape
    x1, y1, x2, y2 = (int(round(value)) for value in box[:4])
    x1 = max(0, min(width - 1, x1))
    y1 = max(0, min(height - 1, y1))
    x2 = max(x1, min(width - 1, x2))
    y2 = max(y1, min(height - 1, y2))
    crop = clean_gray[y1 : y2 + 1, x1 : x2 + 1]
    # 背景清理把背景像素替换为固定灰度 128，偏离 128 的区域视为字形像素。
    mask = (np.abs(crop.astype(np.int16) - 128) > 12).astype(np.uint8) * 255
    inverted = 255 - mask
    return cv2.copyMakeBorder(inverted, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=255)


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
    hybrid = {
        weight: {"exact": 0, "point_correct": 0, "errors": []} for weight in ocr_weights
    }
    prompt_total = 0
    prompt_nonempty = 0
    prompt_samples: list[dict] = []
    target_total = 0
    target_detected = 0
    target_ocr_match = 0
    target_ocr_angles = 0
    distractor_total = 0
    distractor_ocr_match = 0
    evaluated = 0
    failures = 0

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

        candidate_outputs = []
        for box in boxes:
            crop = prepare_candidate_crop(gray, box)
            outputs = [classify(ocr, rotate_image(crop, angle)) for angle in rotations]
            candidate_outputs.append(outputs)

        # OCR 匹配矩阵：每个角度只要命中提示字符就计 1 分，归一化到 0..1。
        ocr_scores = np.zeros((3, len(boxes)), dtype=np.float32)
        for i, prompt_char in enumerate(prompt_chars):
            if not prompt_char:
                continue
            for j, outputs in enumerate(candidate_outputs):
                hits = sum(primary_char(output) == prompt_char for output in outputs)
                ocr_scores[i, j] = hits / max(1, len(outputs))

        base_scores = np.asarray(base["scores"], dtype=np.float32)
        predicted = base["coordinates"]
        if len(expected) == 3 and len(predicted) == 3:
            evaluated += 1
            distances = [
                float(math.hypot(p[0] - q[0], p[1] - q[1]))
                for p, q in zip(predicted, expected)
            ]
            errors.extend(distances)
            point_total += len(expected)
            points_ok = sum(distance <= tolerance for distance in distances)
            baseline_point_correct += points_ok
            if all(distance <= tolerance for distance in distances):
                baseline_exact += 1

            for weight in ocr_weights:
                hybrid_scores = base_scores + weight * ocr_scores
                hybrid_points = assign_from_scores(hybrid_scores, boxes)
                hybrid_distances = [
                    float(math.hypot(p[0] - q[0], p[1] - q[1]))
                    for p, q in zip(hybrid_points, expected)
                ]
                hybrid[weight]["errors"].extend(hybrid_distances)
                hybrid[weight]["point_correct"] += sum(
                    distance <= tolerance for distance in hybrid_distances
                )
                if all(distance <= tolerance for distance in hybrid_distances):
                    hybrid[weight]["exact"] += 1

            # 统计每个期望点对应的候选框，以及该框与提示字形的 OCR 匹配情况。
            for i, point in enumerate(expected):
                target_total += 1
                target_index = next(
                    (
                        index
                        for index, box in enumerate(boxes)
                        if box_contains(box, point)
                    ),
                    None,
                )
                if target_index is None:
                    continue
                target_detected += 1
                target_ocr_angles += sum(
                    primary_char(output) == prompt_chars[i]
                    for output in candidate_outputs[target_index]
                )
                if any(
                    primary_char(output) == prompt_chars[i]
                    for output in candidate_outputs[target_index]
                ):
                    target_ocr_match += 1
                for index in range(len(boxes)):
                    if index == target_index:
                        continue
                    distractor_total += 1
                    if any(
                        primary_char(output) == prompt_chars[i]
                        for output in candidate_outputs[index]
                    ):
                        distractor_ocr_match += 1

            if len(prompt_samples) < args.num_samples:
                prompt_samples.append(
                    {
                        "file": path.name,
                        "prompts": prompt_texts,
                        "prompt_chars": prompt_chars,
                        "baseline": predicted,
                        "expected": expected,
                        "ocr_scores": ocr_scores.round(3).tolist(),
                    }
                )

    def summarize_hybrid(weight: int) -> dict:
        metrics = hybrid[weight]
        return {
            "weight": weight,
            "exact": metrics["exact"],
            "exact_rate": round(metrics["exact"] / max(1, evaluated), 4),
            "point_correct": metrics["point_correct"],
            "point_accuracy": round(metrics["point_correct"] / max(1, point_total), 4),
            "median_error_px": round(
                float(np.median(metrics["errors"])) if metrics["errors"] else 0.0, 1
            ),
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
        "ocr": {
            "prompt_total": prompt_total,
            "prompt_nonempty": prompt_nonempty,
            "prompt_nonempty_rate": round(prompt_nonempty / max(1, prompt_total), 4),
            "target_total": target_total,
            "target_detected": target_detected,
            "target_ocr_match": target_ocr_match,
            "target_ocr_match_rate": round(
                target_ocr_match / max(1, target_detected), 4
            ),
            "target_ocr_angle_hit_rate": round(
                target_ocr_angles / max(1, target_detected * len(rotations)), 4
            ),
            "distractor_total": distractor_total,
            "distractor_ocr_match": distractor_ocr_match,
            "distractor_ocr_match_rate": round(
                distractor_ocr_match / max(1, distractor_total), 4
            ),
        },
        "hybrid": [summarize_hybrid(weight) for weight in ocr_weights],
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
        default="0.1,0.2,0.5",
        help="OCR 匹配分数叠加权重（逗号分隔）",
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
        print("ocr:", report["ocr"])
        for row in report["hybrid"]:
            print("hybrid:", row)
        print("samples:")
        for sample in report["samples"]:
            print(" ", sample["file"], sample["prompts"], sample["prompt_chars"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
