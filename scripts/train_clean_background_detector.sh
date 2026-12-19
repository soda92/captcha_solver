#!/usr/bin/env bash
# 在“背景已清理”的 aTrust 场景图上重新训练 YOLO 字形检测器，并比较端到端指标。
#
# 流程：
#   1. 确认/构建固定背景中位数模板 atrust_backgrounds.npz
#   2. 用 --clean-background 导出只保留 6 个字形框的干净场景图
#   3. 基于 atrust_yolo_smoke2.pt 微调 YOLO
#   4. 用 pipeline --evaluate 比较基线模型和新模型
#
# 用法（默认在仓库根目录，按需覆盖环境变量）：
#   bash scripts/train_clean_background_detector.sh
#   SAMPLES=datasets EPOCHS=20 bash scripts/train_clean_background_detector.sh

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-./.venv/bin/python}"
YOLO="${YOLO:-./.venv/bin/yolo}"
SAMPLES="${SAMPLES:-datasets}"
PROVIDER="${PROVIDER:-atrust}"
BASE_MODEL="${BASE_MODEL:-clickcaptcha/models/atrust_yolo_smoke2.pt}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d-%H%M%S)}"
RUN_DIR="${RUN_DIR:-$ROOT/runs/atrust-$RUN_ID}"
BACKGROUND_MODEL="${BACKGROUND_MODEL:-$RUN_DIR/atrust_backgrounds.npz}"
WORK_DIR="${WORK_DIR:-$RUN_DIR/cleanbg-dataset}"
PROJECT_DIR="${PROJECT_DIR:-$RUN_DIR/yolo-runs}"
RUN_NAME="${RUN_NAME:-atrust-cleanbg}"
EPOCHS="${EPOCHS:-20}"
IMGSZ="${IMGSZ:-416}"
BATCH="${BATCH:-8}"
DEVICE="${DEVICE:-cpu}"
mkdir -p "$RUN_DIR"

# 1. 背景模板：差分清理需要它把非字形像素替换成灰色；写入本次运行目录。
"$PYTHON" -m clickcaptcha.backgrounds build \
  --samples "$SAMPLES" --provider "$PROVIDER" \
  --out "$BACKGROUND_MODEL"

# 2. 导出训练集：只保留 6 字形框的样本，并把场景换成背景清理图。
rm -rf "$WORK_DIR"
"$PYTHON" -m clickcaptcha.labeler.export_boxes \
  --samples "$SAMPLES" --provider "$PROVIDER" --dest "$WORK_DIR" \
  --min-glyphs 6 --max-glyphs 6 --clean-background \
  --background-model "$BACKGROUND_MODEL"

# Ultralytics 的 path 相对当前工作目录解析，这里写成绝对路径避免找不到图片。
ABS_WORK="$(cd "$WORK_DIR" && pwd)"
printf 'path: %s\ntrain: images/train\nval: images/val\nnames:\n  0: glyph\n' \
  "$ABS_WORK" > "$WORK_DIR/data.yaml"

# 3. 微调检测器；关闭水平/垂直翻转，保留小角度旋转增强以贴合验证码字形。
"$YOLO" detect train \
  data="$WORK_DIR/data.yaml" \
  model="$BASE_MODEL" \
  epochs="$EPOCHS" imgsz="$IMGSZ" batch="$BATCH" device="$DEVICE" \
  fliplr=0.0 flipud=0.0 degrees=15.0 \
  project="$PROJECT_DIR" name="$RUN_NAME" exist_ok=True

NEW_MODEL="$PROJECT_DIR/$RUN_NAME/weights/best.pt"
CANDIDATE="$RUN_DIR/atrust_yolo_cleanbg.pt"
cp "$NEW_MODEL" "$CANDIDATE"

# 4. 在同一验证拆分的原始样本上比较基线和新模型（含背景清理与 embedder 打分）。
echo "=== baseline: $BASE_MODEL ==="
"$PYTHON" -m clickcaptcha.pipeline \
  --evaluate --samples "$SAMPLES" --provider "$PROVIDER" --split val \
  --model "$BASE_MODEL" --background-model "$BACKGROUND_MODEL"
echo "=== candidate: $NEW_MODEL ==="
"$PYTHON" -m clickcaptcha.pipeline \
  --evaluate --samples "$SAMPLES" --provider "$PROVIDER" --split val \
  --model "$NEW_MODEL" --background-model "$BACKGROUND_MODEL"
echo "run dir: $RUN_DIR"
echo "background model: $BACKGROUND_MODEL"
echo "saved candidate: $CANDIDATE"
