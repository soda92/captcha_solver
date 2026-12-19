#!/usr/bin/env python3
"""Export the PHIS/EasyConnect linear CRNN ONNX model for pure-Go phisocr.

Usage:
    ./.venv/bin/python scripts/export_go_phis_model.py \
        --model model.onnx --out ../vpn-gui/pkg/phisocr/phis_crnn.bin

Binary layout (PHIS1):
  b"PHIS1\\0\\0\\0" + <u32 classesLen> + <u32 imgW> + <u32 imgH>
  + <u32 numFloats> + classes bytes + float32 little-endian tensors
Tensors: conv1..conv4 (weight, bias), fc weight, fc bias.
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

from solver.vocab import build_vocab

MAGIC = b"PHIS1\x00\x00\x00"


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

    classes, _char_to_idx, _idx_to_char = build_vocab("alphanumeric")
    class_text = "".join(classes)
    if len(class_text) != num_classes:
        raise SystemExit(f"classes length {len(class_text)} != {num_classes}")
    img_w, img_h = 100, 32
    for value in model.graph.input:
        dims = value.type.tensor_type.shape.dim
        if len(dims) == 4:
            img_h = int(dims[2].dim_value or img_h)
            img_w = int(dims[3].dim_value or img_w)

    payload = b"".join(chunk.tobytes() for chunk in chunks)
    floats = len(payload) // 4
    header = (
        MAGIC
        + struct.pack("<IIII", len(class_text), img_w, img_h, floats)
        + class_text.encode("ascii")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(header + payload)
    return floats, num_classes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="model.onnx")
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
