#!/usr/bin/env python3
"""Export a VONE CRNN ONNX model for the pure-Go voneocr package.

Supported architectures:
- linear CRNN (VONE1): 4x Conv -> Linear -> LogSoftmax
- Conv1d-head CRNN (VONE2): 4x Conv -> LayerNorm -> depthwise-separable
  residual Conv1d -> Linear -> LogSoftmax

vpngui runs the forward pass and CTC beam search in pure Go, so only the
float32 tensors and metadata are needed here.

Usage:
    ./.venv/bin/python scripts/export_go_vone_model.py \
        --model clickcaptcha/models/compare-crnn_conv/vone_crnn_conv_split0_init1.onnx \
        --out ../vpn-gui/pkg/voneocr/vone_crnn.bin

Binary layout:
  magic b"VONE1\\0\\0\\0" or b"VONE2\\0\\0\\0"
  + <u32 classesLen> + <u32 imgW> + <u32 imgH> + <u32 numFloats>
  + classes bytes + float32 little-endian tensors

VONE1 tensors: conv1..conv4 (weight, bias), fc weight, fc bias.
VONE2 tensors: conv1..conv4 (weight, bias), LayerNorm weight/bias,
depthwise Conv1d weight/bias, pointwise Conv1d weight/bias, fc weight, fc bias.
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

MAGIC_V1 = b"VONE1\x00\x00\x00"
MAGIC_V2 = b"VONE2\x00\x00\x00"


def export(model_path: Path, out_path: Path) -> tuple[int, int, str]:
    model = onnx.load(str(model_path))
    initializers = {item.name: item for item in model.graph.initializer}

    def tensor(name: str) -> np.ndarray:
        item = initializers.get(name)
        if item is None:
            raise SystemExit(f"missing initializer {name}")
        return numpy_helper.to_array(item).astype("<f4")

    def check_shape(arr: np.ndarray, expected: tuple[int, ...], label: str) -> None:
        if tuple(arr.shape) != expected:
            raise SystemExit(f"{label}: shape {arr.shape}, expected {expected}")

    chunks: list[np.ndarray] = []
    convs = [node for node in model.graph.node if node.op_type == "Conv"]
    if len(convs) not in (4, 6):
        raise SystemExit(f"expected 4 (linear) or 6 (conv head) Conv nodes, got {len(convs)}")
    expected = [(1, 32), (32, 64), (64, 128), (128, 256)]
    for node, (in_ch, out_ch) in zip(convs[:4], expected):
        weight = tensor(node.input[1])
        bias = tensor(node.input[2])
        check_shape(weight, (out_ch, in_ch, 3, 3), "conv weight")
        check_shape(bias, (out_ch,), "conv bias")
        chunks.extend([weight, bias])

    if len(convs) == 6:
        magic = MAGIC_V2
        arch = "crnn_conv"
        norms = [
            node
            for node in model.graph.node
            if node.op_type in ("LayerNormalization", "LayerNorm")
        ]
        if len(norms) != 1:
            raise SystemExit(f"expected 1 LayerNormalization node, got {len(norms)}")
        norm = norms[0]
        norm_w = tensor(norm.input[1])
        norm_b = tensor(norm.input[2])
        check_shape(norm_w, (256,), "LayerNorm weight")
        check_shape(norm_b, (256,), "LayerNorm bias")
        depth_w = tensor(convs[4].input[1])
        depth_b = tensor(convs[4].input[2])
        point_w = tensor(convs[5].input[1])
        point_b = tensor(convs[5].input[2])
        check_shape(depth_w, (256, 1, 3), "depthwise Conv1d weight")
        check_shape(depth_b, (256,), "depthwise Conv1d bias")
        check_shape(point_w, (256, 256, 1), "pointwise Conv1d weight")
        check_shape(point_b, (256,), "pointwise Conv1d bias")
        chunks.extend(
            [norm_w, norm_b, depth_w, depth_b, point_w, point_b]
        )
    else:
        magic = MAGIC_V1
        arch = "crnn"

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
    check_shape(fc_bias, (num_classes,), "fc bias")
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
    header = (
        magic
        + struct.pack("<IIII", len(classes), img_w, img_h, floats)
        + classes.encode("ascii")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(header + payload)
    return floats, num_classes, arch


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    model = Path(args.model)
    if not model.is_file():
        raise SystemExit(f"model not found: {model}")
    out = Path(args.out)
    floats, classes, arch = export(model, out)
    print(
        f"wrote {out} ({arch}, {floats} float32 values, {classes} classes, "
        f"{out.stat().st_size} bytes)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
