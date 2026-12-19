"""在固定验证集上校准 aTrust 匹配器的 embedder 权重与置信度/ margin 阈值。

示例：
    ./.venv/bin/python scripts/calibrate_atrust_matcher.py
    ./.venv/bin/python scripts/calibrate_atrust_matcher.py --json
"""

from __future__ import annotations

import argparse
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


def _load_cache(samples_root: Path, provider: str, split: str, val_fraction: float):
    entries = select_entries(samples_root, provider, split=split, val_fraction=val_fraction)
    model = load_yolo(default_model_path())
    background_model = load_default_background_model()
    cache = []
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
        if start <= 0 or start >= len(gray):
            continue
        caption, glyph_boxes = caption_templates(gray, start)
        boxes = detect_boxes(model, image[:start])
        cache.append(
            (gray, start, caption, glyph_boxes, boxes, entry.get("points") or [])
        )
    return cache


def _evaluate(cache, embedder, weight: float, assignment_mode: str, tolerance: float):
    rows = []
    for gray, start, caption, glyph_boxes, boxes, expected in cache:
        try:
            result = match_candidates(
                gray,
                start,
                caption,
                glyph_boxes,
                boxes,
                embedder=embedder,
                embedder_weight=weight,
                assignment_mode=assignment_mode,
            )
            predicted = result["coordinates"]
            distances = [
                float(math.hypot(p[0] - q[0], p[1] - q[1]))
                for p, q in zip(predicted, expected)
            ]
            exact = (
                len(predicted) == 3
                and len(expected) == 3
                and all(distance <= tolerance for distance in distances)
            )
            margins = [float(value) for value in result["point_assignment_margins"]]
            rows.append(
                {
                    "exact": exact,
                    "point_correct": sum(
                        distance <= tolerance for distance in distances
                    ),
                    "point_total": len(expected),
                    "min_assignment_margin": min(margins) if margins else -1.0,
                    "min_confidence": float(result["confidence"]),
                }
            )
        except Exception:  # noqa: BLE001 - 失败样本按错误计入
            rows.append(
                {
                    "exact": False,
                    "point_correct": 0,
                    "point_total": len(expected),
                    "min_assignment_margin": -1.0,
                    "min_confidence": -1.0,
                }
            )
    return rows


def _threshold_table(rows: list[dict], metric: str) -> list[dict]:
    values = sorted({round(row[metric], 3) for row in rows})
    if not values:
        return []
    step = max(1, len(values) // 10)
    thresholds = sorted(set(values[::step]) | {values[0], values[-1]})
    table = []
    for threshold in thresholds:
        kept = [row for row in rows if row[metric] >= threshold]
        if not kept:
            continue
        table.append(
            {
                "threshold": threshold,
                "coverage": round(len(kept) / len(rows), 3),
                "exact_rate": round(
                    sum(row["exact"] for row in kept) / len(kept), 3
                ),
                "exact": sum(row["exact"] for row in kept),
                "total": len(kept),
            }
        )
    return table


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--samples", type=Path, default=Path("datasets"))
    parser.add_argument("--provider", default="atrust")
    parser.add_argument("--split", choices=("train", "val", "all"), default="val")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--tolerance", type=float, default=15.0)
    parser.add_argument(
        "--embedder",
        type=Path,
        default=None,
        help="optional embedder checkpoint path",
    )
    parser.add_argument("--assignment-mode", default="sum")
    parser.add_argument(
        "--weights",
        default="0.0,0.05,0.10,0.15,0.20,0.25,0.30,0.40",
        help="comma-separated embedder weights to sweep",
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    weights = [float(value) for value in args.weights.split(",") if value.strip()]
    cache = _load_cache(
        args.samples, args.provider, args.split, args.val_fraction
    )
    embedder = load_matching_embedder(args.embedder)
    sweep = []
    best = None
    for weight in weights:
        rows = _evaluate(cache, embedder, weight, args.assignment_mode, args.tolerance)
        exact = sum(row["exact"] for row in rows)
        point_correct = sum(row["point_correct"] for row in rows)
        point_total = sum(row["point_total"] for row in rows)
        entry = {
            "weight": weight,
            "images": len(rows),
            "exact": exact,
            "exact_rate": round(exact / max(1, len(rows)), 4),
            "point_accuracy": round(point_correct / max(1, point_total), 4),
        }
        sweep.append(entry)
        if best is None or exact > best["exact"]:
            best = {"entry": entry, "rows": rows}
    report = {
        "provider": args.provider,
        "split": args.split,
        "embedder": str(args.embedder) if args.embedder else "default",
        "assignment_mode": args.assignment_mode,
        "default_weight": EMBEDDER_WEIGHT,
        "sweep": sweep,
        "best": best["entry"] if best else None,
        "thresholds": (
            {
                "min_confidence": _threshold_table(
                    best["rows"], "min_confidence"
                ),
                "min_assignment_margin": _threshold_table(
                    best["rows"], "min_assignment_margin"
                ),
            }
            if best
            else {}
        ),
    }
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0
    for entry in sweep:
        print(
            f"weight={entry['weight']:.2f}: exact {entry['exact']}/{entry['images']} "
            f"({entry['exact_rate'] * 100:.1f}%), point {entry['point_accuracy'] * 100:.1f}%"
        )
    if best:
        print(f"best weight: {best['entry']['weight']:.2f}")
        for metric, table in report["thresholds"].items():
            print(f"\n{metric}:")
            for row in table:
                print(
                    f"  >= {row['threshold']:.3f}: coverage {row['coverage'] * 100:.0f}%, "
                    f"exact {row['exact_rate'] * 100:.1f}% ({row['exact']}/{row['total']})"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
