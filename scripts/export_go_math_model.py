#!/usr/bin/env python3
"""Export model_math.onnx weights to the compact binary embedded by vpngui.

The Guanxin arithmetic CAPTCHA model is tiny: 4x (Conv+ReLU+MaxPool) -> one
MatMul + bias -> LogSoftmax. vpngui runs the forward pass in pure Go, so only
the float32 tensors are needed here.

Usage:
    .venv/bin/python scripts/export_go_math_model.py \
        --model model_math.onnx --out ../vpn-gui/pkg/guanxin/captcha_model.bin

Binary layout: b"GXMM1\\0\\0\\0" + <uint32 count> + float32 little-endian tensors
in the fixed order below.
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

TENSORS = [
    ("onnx::Conv_55", (32, 1, 3, 3)),
    ("onnx::Conv_56", (32,)),
    ("onnx::Conv_58", (64, 32, 3, 3)),
    ("onnx::Conv_59", (64,)),
    ("onnx::Conv_61", (128, 64, 3, 3)),
    ("onnx::Conv_62", (128,)),
    ("onnx::Conv_64", (256, 128, 3, 3)),
    ("onnx::Conv_65", (256,)),
    ("onnx::MatMul_66", (256, 14)),
    ("fc.bias", (14,)),
]


def export(model_path: Path, out_path: Path) -> int:
    model = onnx.load(str(model_path))
    initializers = {item.name: item for item in model.graph.initializer}
    chunks = []
    for name, shape in TENSORS:
        item = initializers.get(name)
        if item is None:
            raise SystemExit(f"missing initializer {name}")
        arr = numpy_helper.to_array(item).astype("<f4")
        if tuple(arr.shape) != shape:
            raise SystemExit(f"{name}: shape {arr.shape}, expected {shape}")
        chunks.append(arr.reshape(-1).tobytes())
    payload = b"".join(chunks)
    floats = len(payload) // 4
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(b"GXMM1\0\0\0" + struct.pack("<I", floats) + payload)
    return floats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="model_math.onnx")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    model = Path(args.model)
    if not model.is_file():
        raise SystemExit(f"model not found: {model}")
    out = Path(args.out)
    floats = export(model, out)
    print(f"wrote {out} ({floats} float32 values, {out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
