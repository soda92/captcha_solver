"""在导出的数据集上评估点击验证码基线。

数据集由 vpngui 的 ``scripts/captcha/export_click.py`` 生成：
``labels.jsonl`` 与 ``images/`` 目录位于同一级，点坐标以像素为单位并按点击顺序排列。

当求解器返回的点数与真值点数相同，且每个预测点都在其真值点的
``--tolerance`` 像素范围内（包含顺序）时，该样本视为成功。
默认跳过已拒绝的样本（``rejected: true``）。
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

from clickcaptcha.solver import solve_image


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="directory containing labels.jsonl and images/",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=15.0,
        help="pixel radius for a point to count as correct (default: %(default)s)",
    )
    parser.add_argument(
        "--include-rejected",
        action="store_true",
        help="evaluate rejected samples too",
    )
    args = parser.parse_args(argv)

    manifest = args.dataset / "labels.jsonl"
    if not manifest.is_file():
        print(f"no labels.jsonl in {args.dataset}", file=sys.stderr)
        return 1

    total = 0
    exact = 0
    all_errors: list[float] = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("rejected") and not args.include_rejected:
            continue
        expected = record.get("points") or []
        image = args.dataset / record["image"]
        try:
            payload = solve_image(image)
        except Exception as exc:  # noqa: BLE001 - 评估边界
            print(f"{image.name}: solver error: {exc}")
            total += 1
            continue

        predicted = payload["coordinates"]
        errors = []
        if len(predicted) == len(expected):
            errors = [math.dist(p, q) for p, q in zip(predicted, expected)]
        ok = bool(errors) and all(e <= args.tolerance for e in errors)
        total += 1
        exact += int(ok)
        all_errors.extend(errors)
        print(
            f"{image.name}: {'OK ' if ok else 'FAIL'} "
            f"pred={predicted} expected={expected} "
            f"errors={[round(e, 1) for e in errors]} conf={payload['confidence']:.2f}"
        )

    if total == 0:
        print("no samples", file=sys.stderr)
        return 1
    print(
        f"exact {exact}/{total} = {exact / total:.0%}; "
        f"mean point error {statistics.fmean(all_errors):.1f}px; "
        f"median {statistics.median(all_errors):.1f}px; tolerance {args.tolerance}px"
    )
    return 0 if exact > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
