"""Export click-box annotations as YOLO labels and source/target crops.

    uv run --extra click python -m clickcaptcha.labeler.export_boxes \\
        --provider atrust --dest /tmp/atrust-boxes

Writes images/{train,val}, labels/{train,val}, data.yaml, crops/{prompt,target},
pairs.jsonl, boxes.jsonl and dataset.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .boxes import export_boxes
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
    args = parser.parse_args(argv)
    summary = export_boxes(
        args.samples,
        args.dest,
        args.provider,
        val_fraction=args.val_fraction,
        reviewed_only=args.reviewed_only,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
