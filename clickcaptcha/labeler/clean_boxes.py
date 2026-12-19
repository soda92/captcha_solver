"""清理已保存样本中的嵌套/重复字形框。

    uv run --extra click python -m clickcaptcha.labeler.clean_boxes \
        --provider atrust --samples datasets
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .boxes import clean_stored_boxes, repair_auto_boxes
from .config import default_samples


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--samples", type=Path, default=default_samples())
    parser.add_argument("--provider", default="atrust")
    parser.add_argument("--backup", type=Path, default=None)
    parser.add_argument(
        "--repair-auto",
        action="store_true",
        help="also repair incomplete/extra auto glyph boxes using residual masks",
    )
    args = parser.parse_args(argv)
    backup = args.backup
    if backup is None:
        backup = (
            args.samples
            / args.provider
            / "index.jsonl.pre-clean"
        )
    summary = clean_stored_boxes(
        args.samples,
        args.provider,
        backup_path=backup,
        verbose=True,
    )
    result = {"dedupe": summary}
    if args.repair_auto:
        repair_backup = backup.with_name(backup.name + ".repair")
        result["repair_auto"] = repair_auto_boxes(
            args.samples,
            args.provider,
            backup_path=repair_backup,
            verbose=True,
        )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
