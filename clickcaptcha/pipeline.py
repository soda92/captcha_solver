"""端到端 aTrust 评估：YOLO 字形检测器 + 模板匹配。

YOLO 检测器给出场景中的字形候选框；校正后的字幕条中每个提示字形都会用现有
的旋转/缩放模板匹配器，与每个候选框周围的局部场景进行匹配，再按提示顺序取
最优的一一对应关系，得到预测的点击中心。

    python -m clickcaptcha.pipeline --evaluate --provider atrust --split val

这里评估的是整条流水线，而不仅仅是检测器 mAP：候选召回率、匹配点准确率、
精确点击准确率和定位误差。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from clickcaptcha.backgrounds import DEFAULT_CLEAN_THRESHOLD
from clickcaptcha.labeler.config import default_samples

from .atrust.detector import (
    MODELS_DIR,
    default_model_path,
    detect_boxes,
    load_yolo,
)
from .atrust.evaluation import (
    _val_member,
    evaluate_pipeline,
    format_report,
    select_entries,
)
from .atrust.matcher import (
    _assignment_objective,
    _local_match_score,
    EMBEDDER_WEIGHT,
    LOCAL_PAD,
    LOCAL_PATCH,
    default_embedder_path,
    load_matching_embedder,
    match_candidates,
    solve_decoded_image,
    solve_image,
    solve_image_bytes,
)


__all__ = [
    "MODELS_DIR",
    "EMBEDDER_WEIGHT",
    "LOCAL_PAD",
    "LOCAL_PATCH",
    "_assignment_objective",
    "_local_match_score",
    "_val_member",
    "default_embedder_path",
    "default_model_path",
    "detect_boxes",
    "evaluate_pipeline",
    "format_report",
    "load_matching_embedder",
    "load_yolo",
    "match_candidates",
    "select_entries",
    "solve_decoded_image",
    "solve_image",
    "solve_image_bytes",
]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--samples", type=Path, default=default_samples())
    parser.add_argument("--provider", default="atrust")
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--split", choices=("train", "val", "all"), default="val")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--conf", type=float, default=0.15)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--tolerance", type=float, default=15.0)
    parser.add_argument("--background-model", type=Path, default=None)
    parser.add_argument("--no-background", action="store_true")
    parser.add_argument("--clean-threshold", type=int, default=DEFAULT_CLEAN_THRESHOLD)
    parser.add_argument("--no-embedder", action="store_true")
    parser.add_argument("--embedder-weight", type=float, default=EMBEDDER_WEIGHT)
    parser.add_argument(
        "--ocr-weight",
        type=float,
        default=0.0,
        help="OCR 辅助匹配权重（0 为关闭；推荐 0.5，需要额外安装 ddddocr）",
    )
    parser.add_argument(
        "--assignment-mode",
        choices=("sum", "row_z", "row_norm"),
        default="sum",
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if not args.evaluate:
        parser.print_help()
        return 1
    bg_model = None
    if args.background_model is not None:
        from clickcaptcha.backgrounds import load_background_model

        bg_model = load_background_model(args.background_model)
    result = evaluate_pipeline(
        args.samples,
        args.provider,
        model_path=args.model,
        split=args.split,
        val_fraction=args.val_fraction,
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        tolerance=args.tolerance,
        background_model=bg_model,
        no_background=args.no_background,
        clean_threshold=args.clean_threshold,
        embedder_weight=args.embedder_weight,
        no_embedder=args.no_embedder,
        assignment_mode=args.assignment_mode,
        ocr_weight=args.ocr_weight,
    )
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(format_report(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
