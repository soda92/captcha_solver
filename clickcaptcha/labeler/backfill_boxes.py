"""Backfill auto prompt/target/distractor boxes for existing click samples.

uv run --extra click python -m clickcaptcha.labeler.backfill_boxes --provider atrust
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .boxes import backfill_boxes
from .config import default_samples


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--samples", type=Path, default=default_samples())
    parser.add_argument("--provider", default="atrust")
    parser.add_argument("--no-distractors", action="store_true")
    parser.add_argument("--force", action="store_true", help="overwrite existing boxes")
    parser.add_argument(
        "--skip-reviewed",
        action="store_true",
        help="never overwrite boxes saved as reviewed",
    )
    parser.add_argument("--limit", type=int, help="stop after N updated samples")
    args = parser.parse_args(argv)
    counts = backfill_boxes(
        args.samples,
        args.provider,
        include_distractors=not args.no_distractors,
        force=args.force,
        skip_reviewed=args.skip_reviewed,
        limit=args.limit,
    )
    print(
        f"{args.provider}: updated {counts['updated']} / {counts['total']} "
        f"(skipped {counts['skipped']}, failed {counts['failed']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
