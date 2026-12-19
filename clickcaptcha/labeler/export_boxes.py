"""将点击框标注导出为 YOLO 标签以及源/目标裁剪图。

    uv run --extra click python -m clickcaptcha.labeler.export_boxes \\
        --provider atrust --dest /tmp/atrust-boxes

写入 images/{train,val}、labels/{train,val}、data.yaml、crops/{prompt,target}、
pairs.jsonl、boxes.jsonl 和 dataset.json。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .box_export import export_boxes
from .config import default_samples


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--samples", type=Path, default=default_samples())
    parser.add_argument("--provider", default="atrust")
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument(
        "--reviewed-only",
        action="store_true",
        help="only export samples whose boxes are all marked reviewed",
    )
    parser.add_argument(
        "--min-glyphs",
        type=int,
        default=0,
        help="skip samples with fewer glyph boxes after deduplication",
    )
    parser.add_argument(
        "--max-glyphs",
        type=int,
        default=0,
        help="skip samples with more glyph boxes after deduplication",
    )
    parser.add_argument(
        "--clean-background",
        action="store_true",
        help="replace non-glyph photo pixels using the background template",
    )
    parser.add_argument(
        "--background-model",
        type=Path,
        default=None,
        help="background templates path used with --clean-background",
    )
    args = parser.parse_args(argv)
    summary = export_boxes(
        args.samples,
        args.dest,
        args.provider,
        val_fraction=args.val_fraction,
        reviewed_only=args.reviewed_only,
        min_glyphs=args.min_glyphs,
        max_glyphs=args.max_glyphs,
        clean_background=args.clean_background,
        background_model_path=args.background_model,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
