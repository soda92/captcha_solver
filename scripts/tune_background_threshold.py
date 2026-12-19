"""扫描背景残差阈值，比较 aTrust YOLO+匹配流水线的端到端指标。

背景模板差分先把亮色字形从照片背景中分离出来：
    gray_diff = abs(gray(image) - gray(background_template))
再按阈值保留字形像素。阈值太低会残留背景纹理，太高会漏掉浅色字形笔画。
这个脚本在固定的验证集拆分上逐个试阈值，输出：
    - detector_recall: 目标点被检测框覆盖的比例
    - exact_six: 恰好检测到 6 个字形的图片比例
    - point_accuracy / exact_rate: 3 个点击点的逐点和全对准确率

示例（在仓库根目录运行）：
    uv run --extra click python scripts/tune_background_threshold.py \
        --samples datasets --provider atrust --thresholds 12,16,20,25
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# 直接执行 scripts/ 下的文件时，把仓库根目录加入导入路径。
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from clickcaptcha.labeler.config import default_samples  # noqa: E402
from clickcaptcha.pipeline import (  # noqa: E402
    EMBEDDER_WEIGHT,
    evaluate_pipeline,
)


def parse_thresholds(value: str) -> list[int]:
    thresholds: list[int] = []
    for part in str(value).split(","):
        part = part.strip()
        if not part:
            continue
        threshold = int(part)
        if threshold < 0 or threshold > 255:
            raise argparse.ArgumentTypeError("threshold must be in 0..255")
        thresholds.append(threshold)
    if not thresholds:
        raise argparse.ArgumentTypeError("at least one threshold is required")
    return thresholds


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--samples", type=Path, default=default_samples())
    parser.add_argument("--provider", default="atrust")
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--split", default="val")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--tolerance", type=float, default=15.0)
    parser.add_argument("--thresholds", default="12,16,20,25")
    parser.add_argument("--embedder-weight", type=float, default=EMBEDDER_WEIGHT)
    parser.add_argument("--no-embedder", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    thresholds = parse_thresholds(args.thresholds)
    rows = []
    for threshold in thresholds:
        result = evaluate_pipeline(
            args.samples,
            args.provider,
            model_path=args.model,
            split=args.split,
            val_fraction=args.val_fraction,
            tolerance=args.tolerance,
            clean_threshold=threshold,
            embedder_weight=args.embedder_weight,
            no_embedder=args.no_embedder,
        )
        rows.append(
            {
                "threshold": threshold,
                "images": result["images"],
                "detector_recall": result["detector_recall"],
                "exact_six_rate": result["candidates_exact_six_rate"],
                "point_accuracy": result["point_accuracy"],
                "exact_rate": result["exact_rate"],
                "median_error_px": result["median_error_px"],
            }
        )
        print(
            f"threshold {threshold:3d}: "
            f"recall {result['detector_recall'] * 100:5.1f}% · "
            f"exact-six {result['candidates_exact_six_rate'] * 100:5.1f}% · "
            f"point {result['point_accuracy'] * 100:5.1f}% · "
            f"exact {result['exact_rate'] * 100:5.1f}% · "
            f"median {result['median_error_px']:g}px",
            flush=True,
        )
    if args.json:
        print(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
