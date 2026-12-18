#!/usr/bin/env python3
"""Export a linear VONE CRNN ONNX model for the pure-Go voneocr package.

The exported VONE model is a CRNN with a linear sequence head:
4x (Conv+BN folded into Conv+ReLU+MaxPool) -> Linear -> LogSoftmax.
vpngui runs this forward pass and CTC beam search in pure Go, so only the
float32 tensors and metadata are needed here.

Usage:
    ./.venv/bin/python scripts/export_go_vone_model.py \
        --model clickcaptcha/models/compare-pilot/vone_crnn_seed0.onnx \
        --out ../vpn-gui/pkg/voneocr/vone_crnn.bin

Binary layout:
  b"VONE1\\0\\0\\0" + <u32 classesLen> + <u32 imgW> + <u32 imgH>
  + <u32 numFloats> + classes bytes + float32 little-endian tensors
Tensors are stored in order: conv1..conv4 (weight then bias), fc weight, fc bias.
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

MAGIC = b"VONE1\x00\x00\x00"


def export(model_path: Path, out_path: Path) -> tuple[int, int]:
    model = onnx.load(str(model_path))
    initializers = {item.name: item for item in model.graph.initializer}

    def tensor(name: str) -> np.ndarray:
        item = initializers.get(name)
        if item is None:
            raise SystemExit(f"missing initializer {name}")
        return numpy_helper.to_array(item).astype("<f4")

    chunks: list[np.ndarray] = []
    convs = [node for node in model.graph.node if node.op_type == "Conv"]
    if len(convs) != 4:
        raise SystemExit(f"expected 4 Conv nodes, found {len(convs)}")
    expected = [(1, 32), (32, 64), (64, 128), (128, 256)]
    for node, (in_ch, out_ch) in zip(convs, expected):
        weight = tensor(node.input[1])
        bias = tensor(node.input[2])
        if tuple(weight.shape) != (out_ch, in_ch, 3, 3):
            raise SystemExit(f"unexpected conv weight shape {weight.shape}")
        if tuple(bias.shape) != (out_ch,):
            raise SystemExit(f"unexpected conv bias shape {bias.shape}")
        chunks.extend([weight, bias])

    matmuls = [node for node in model.graph.node if node.op_type == "MatMul"]
    if len(matmuls) != 1:
        raise SystemExit(f"expected 1 MatMul node, found {len(matmuls)}")
    fc_weight = tensor(matmuls[0].input[1])
    adds = [node for node in model.graph.node if node.op_type == "Add"]
    if not adds:
        raise SystemExit("missing fc bias Add node")
    fc_bias = tensor(adds[-1].input[0])
    if fc_weight.ndim != 2 or fc_weight.shape[0] != 256:
        raise SystemExit(f"unexpected fc weight shape {fc_weight.shape}")
    num_classes = int(fc_weight.shape[1])
    if tuple(fc_bias.shape) != (num_classes,):
        raise SystemExit(f"unexpected fc bias shape {fc_bias.shape}")
    chunks.extend([fc_weight, fc_bias])

    meta_path = Path(str(model_path) + ".json")
    meta_path = meta_path if meta_path.is_file() else model_path.with_suffix(".json")
    if not meta_path.is_file():
        raise SystemExit(f"metadata sidecar not found for {model_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    classes = str("".join(meta.get("classes") or []))
    if len(classes) != num_classes:
        raise SystemExit(f"classes length {len(classes)} != {num_classes}")
    img_w = int(meta.get("img_width", 200))
    img_h = int(meta.get("img_height", 60))

    payload = b"".join(chunk.tobytes() for chunk in chunks)
    floats = len(payload) // 4
    header = MAGIC + struct.pack(
        "<IIII", len(classes), img_w, img_h, floats
    ) + classes.encode("ascii")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(header + payload)
    return floats, num_classes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    model = Path(args.model)
    if not model.is_file():
        raise SystemExit(f"model not found: {model}")
    out = Path(args.out)
    floats, classes = export(model, out)
    print(
        f"wrote {out} ({floats} float32 values, {classes} classes, "
        f"{out.stat().st_size} bytes)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
