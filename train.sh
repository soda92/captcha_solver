#!/bin/sh
# Train, export (ONNX) and evaluate a model.
# Use: ./train.sh [alphanumeric|math]
set -eu
task=${1:-alphanumeric}
uv run python -m trainer --train "$task" --eval "$task"
