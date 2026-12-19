"""对 aTrust 固定验证集失败样本做错误分类（检测/定位/相似字形分配）。

示例：
    ./.venv/bin/python scripts/analyze_atrust_failures.py
    ./.venv/bin/python scripts/analyze_atrust_failures.py --json
"""

from __future__ import annotations

import argparse
import collections
import json
import math
from pathlib import Path

import cv2

from clickcaptcha.backgrounds import (
    DEFAULT_CLEAN_THRESHOLD,
    clean_image,
    load_default_background_model,
)
from clickcaptcha.pipeline import (
    EMBEDDER_WEIGHT,
    default_model_path,
    detect_boxes,
    load_matching_embedder,
    load_yolo,
    match_candidates,
    select_entries,
)
from clickcaptcha.solver import caption_start, caption_templates


def box_contains(box, point, pad: float = 0.0) -> bool:
    x, y = point
    x1, y1, x2, y2 = box[:4]
    return x1 - pad <= x <= x2 + pad and y1 - pad <= y <= y2 + pad


def box_iou(a, b) -> float:
    a, b = a[:4], b[:4]
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    if x2 < x1 or y2 < y1:
        return 0.0
    inter = (x2 - x1 + 1) * (y2 - y1 + 1)
    area_a = (a[2] - a[0] + 1) * (a[3] - a[1] + 1)
    area_b = (b[2] - b[0] + 1) * (b[3] - b[1] + 1)
    return inter / (area_a + area_b - inter)


def analyze(args) -> dict:
    entries = select_entries(
        args.samples, args.provider, split=args.split, val_fraction=args.val_fraction
    )
    model = load_yolo(default_model_path())
    background_model = load_default_background_model()
    embedder = load_matching_embedder(args.embedder)
    failures = []
    point_categories = collections.Counter()
    sample_categories = collections.Counter()
    prompt_parse_failures = 0
    tolerance = float(args.tolerance)

    for entry in entries:
        image = cv2.imread(str(entry["_file"]), cv2.IMREAD_COLOR)
        if image is None:
            continue
        if background_model is not None:
            image, _ = clean_image(
                image, background_model, threshold=DEFAULT_CLEAN_THRESHOLD
            )
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        start = int(entry.get("photo_start") or caption_start(gray))
        if start <= 0 or start >= len(gray):
            start = caption_start(gray)
        caption, glyphs = caption_templates(gray, start)
        boxes = detect_boxes(model, image[:start])
        expected = entry.get("points") or []
        try:
            result = match_candidates(
                gray,
                start,
                caption,
                glyphs,
                boxes,
                embedder=embedder,
                embedder_weight=args.embedder_weight,
            )
        except Exception:  # noqa: BLE001
            point_categories["solver_error"] += 1
            sample_categories[("solver_error",)] += 1
            failures.append(
                {
                    "sha12": str(entry.get("image_sha256", ""))[:12],
                    "cats": ["solver_error"],
                }
            )
            continue
        predicted = result["coordinates"]
        margins = result["point_assignment_margins"]
        confidences = result["point_confidences"]
        stored_boxes = entry.get("boxes") or []
        prompts = {
            int(box["order"]): box["box"]
            for box in stored_boxes
            if box.get("role") == "prompt" and box.get("order")
        }
        if len(glyphs) == 3 and len(prompts) == 3:
            for index, glyph in enumerate(glyphs, 1):
                glyph_box = [glyph[0], glyph[1] + start, glyph[2], glyph[3] + start]
                if box_iou(glyph_box, prompts[index]) < 0.5:
                    prompt_parse_failures += 1
        distances = [
            math.hypot(p[0] - q[0], p[1] - q[1])
            for p, q in zip(predicted, expected)
        ]
        if len(distances) == 3 and all(d <= tolerance for d in distances):
            continue
        targets = {
            int(box["target_order"]): box["box"]
            for box in stored_boxes
            if box.get("target_order") is not None
        }
        centers = [
            ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0, box[:4])
            for box in boxes
        ]
        wrong_categories = []
        for index in range(3):
            if index >= len(predicted) or index >= len(expected):
                wrong_categories.append("other")
                point_categories["other"] += 1
                continue
            point, wanted = predicted[index], expected[index]
            if math.hypot(point[0] - wanted[0], point[1] - wanted[1]) <= tolerance:
                continue
            target_box = targets.get(index + 1)
            detector_hit = any(
                (wanted[0] - cx) ** 2 + (wanted[1] - cy) ** 2 <= tolerance**2
                for cx, cy, _ in centers
            )
            if not detector_hit:
                category = "detector_missing_expected"
            elif target_box is not None and box_contains(target_box, point, pad=2):
                category = "localization_same_glyph"
            else:
                containing = [
                    (cx, cy, box)
                    for cx, cy, box in centers
                    if box_contains(box, point, pad=3)
                ]
                if not containing and centers:
                    containing = [
                        min(
                            centers,
                            key=lambda item: (item[0] - point[0]) ** 2
                            + (item[1] - point[1]) ** 2,
                        )
                    ]
                predicted_box = containing[0][2] if containing else None
                if (
                    target_box is not None
                    and predicted_box is not None
                    and box_iou(predicted_box, target_box) > 0.25
                ):
                    category = "localization_same_glyph"
                else:
                    other_target = any(
                        order != index + 1
                        and predicted_box is not None
                        and box_iou(predicted_box, box) > 0.25
                        for order, box in targets.items()
                    )
                    category = (
                        "assignment_other_target"
                        if other_target
                        else "assignment_distractor"
                    )
            wrong_categories.append(category)
            point_categories[category] += 1
        combo = tuple(wrong_categories)
        sample_categories[combo] += 1
        failures.append(
            {
                "sha12": str(entry.get("image_sha256", ""))[:12],
                "label": entry.get("label"),
                "cats": wrong_categories,
                "dists": [round(distance, 1) for distance in distances],
                "margins": [round(float(value), 3) for value in margins],
                "confs": [round(float(value), 3) for value in confidences],
            }
        )
    return {
        "images": len(entries),
        "failures": len(failures),
        "wrong_points": sum(point_categories.values()),
        "prompt_parse_failures": prompt_parse_failures,
        "point_categories": dict(point_categories),
        "sample_categories": {" + ".join(key): value for key, value in sample_categories.items()},
        "failure_rows": failures,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--samples", type=Path, default=Path("datasets"))
    parser.add_argument("--provider", default="atrust")
    parser.add_argument("--split", choices=("train", "val", "all"), default="val")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--tolerance", type=float, default=15.0)
    parser.add_argument("--embedder", type=Path, default=None)
    parser.add_argument("--embedder-weight", type=float, default=EMBEDDER_WEIGHT)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    report = analyze(args)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0
    print(
        f"images={report['images']} failures={report['failures']} "
        f"wrong_points={report['wrong_points']} "
        f"prompt_parse_failures={report['prompt_parse_failures']}"
    )
    print("point categories:", report["point_categories"])
    print("sample combinations:")
    for key, count in sorted(
        report["sample_categories"].items(), key=lambda item: -item[1]
    ):
        print(f"  {key}: {count}")
    print("failure rows:")
    for row in sorted(report["failure_rows"], key=lambda item: item["sha12"]):
        print(
            f"  {row['sha12']} cats={row['cats']} dists={row['dists']} "
            f"margins={row['margins']} confs={row['confs']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
