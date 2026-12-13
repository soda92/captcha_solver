"""Export a VONE checkpoint to ONNX plus a JSON metadata sidecar (no training).

    uv run --no-dev python -m solver.export_vone \
        --checkpoint clickcaptcha/models/vone.pth --out dist/vone.onnx

The sidecar (``vone.onnx.json``) records the alphabet, image size and arch so
``vone_standalone.py`` can decode without PyTorch.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from solver.ml_solver import build_crnn

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = ROOT / "clickcaptcha" / "models" / "vone.pth"
DEFAULT_ONNX = DEFAULT_CHECKPOINT.with_suffix(".onnx")


def sidecar_path(onnx_path: Path) -> Path:
    return onnx_path.with_name(onnx_path.name + ".json")


def export(checkpoint_path: Path, onnx_path: Path, opset: int = 17) -> dict:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model = build_crnn(checkpoint.get("arch", "crnn"), len(checkpoint["classes"]))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    width = int(checkpoint.get("img_width", 100))
    height = int(checkpoint.get("img_height", 32))
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        torch.randn(1, 1, height, width),
        str(onnx_path),
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch"}, "output": {1: "batch"}},
        opset_version=opset,
    )
    meta = {
        "charset": checkpoint.get("charset", ""),
        "classes": checkpoint["classes"],
        "img_width": width,
        "img_height": height,
        "arch": checkpoint.get("arch", "crnn"),
    }
    sidecar_path(onnx_path).write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return meta


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--out", type=Path, default=DEFAULT_ONNX)
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args(argv)
    meta = export(args.checkpoint, args.out, args.opset)
    print(
        f"exported {args.out} + {sidecar_path(args.out)} "
        f"({meta['img_width']}x{meta['img_height']}, {len(meta['classes'])} classes)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
