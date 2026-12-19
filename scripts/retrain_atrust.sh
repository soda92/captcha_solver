#!/usr/bin/env bash
# 一键重训 aTrust embedder + clean-background YOLO 检测器。
# 所有产物写入 git-ignored 的 runs/atrust-<timestamp>/，不覆盖默认模型。

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_ID="${RUN_ID:-$(date +%Y%m%d-%H%M%S)}"
RUN_DIR="${RUN_DIR:-$ROOT/runs/atrust-$RUN_ID}"
export RUN_DIR

bash "$ROOT/scripts/train_atrust_embedder.sh"
bash "$ROOT/scripts/train_clean_background_detector.sh"

echo "all candidates saved under: $RUN_DIR"
