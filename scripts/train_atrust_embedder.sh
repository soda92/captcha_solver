#!/usr/bin/env bash
# 在本次独立运行目录中微调 aTrust 字形匹配 embedder。
#
# 输出到 git-ignored 的 runs/atrust-<timestamp>/embedder_ft.pt（以及 .json），
# 不会覆盖 clickcaptcha/models/ 中的当前默认模型。
#
# 用法：
#   bash scripts/train_atrust_embedder.sh
#   EMBEDDER_STEPS=1200 RUN_ID=exp1 bash scripts/train_atrust_embedder.sh

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-./.venv/bin/python}"
SAMPLES="${SAMPLES:-datasets}"
PROVIDER="${PROVIDER:-atrust}"
BASE_EMBEDDER="${BASE_EMBEDDER:-clickcaptcha/models/embedder.pt}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d-%H%M%S)}"
RUN_DIR="${RUN_DIR:-$ROOT/runs/atrust-$RUN_ID}"
EMBEDDER_STEPS="${EMBEDDER_STEPS:-800}"
BATCH="${BATCH:-32}"
VAL_FRACTION="${VAL_FRACTION:-0.2}"
SEED="${SEED:-0}"
mkdir -p "$RUN_DIR"
OUT="$RUN_DIR/embedder_ft.pt"

EXTRA_ARGS=()
if [ "${CURVE_AUG:-0}" = "1" ]; then EXTRA_ARGS+=(--curve-aug); fi
if [ "${HARD_NEGATIVES:-0}" = "1" ]; then EXTRA_ARGS+=(--hard-negatives); fi
if [ "${BACKGROUND_NEGATIVES:-0}" = "1" ]; then EXTRA_ARGS+=(--background-negatives); fi
if [ "${HOLDOUT_PIPELINE_VAL:-0}" = "1" ]; then EXTRA_ARGS+=(--holdout-pipeline-val); fi
if [ -n "${EDITED_WEIGHT:-}" ]; then EXTRA_ARGS+=(--edited-weight "$EDITED_WEIGHT"); fi
if [ -n "${HARD_NEGATIVE_PROB:-}" ]; then
  EXTRA_ARGS+=(--hard-negative-prob "$HARD_NEGATIVE_PROB")
fi

"$PYTHON" -m clickcaptcha.trainer.train \
  --steps 0 --init "$BASE_EMBEDDER" \
  --real-steps "$EMBEDDER_STEPS" --batch "$BATCH" \
  --eval-every 100 --val-fraction "$VAL_FRACTION" --seed "$SEED" \
  --samples "$SAMPLES" --provider "$PROVIDER" \
  --out "$OUT" \
  "${EXTRA_ARGS[@]}"

echo "run dir: $RUN_DIR"
echo "saved candidate: $OUT"
