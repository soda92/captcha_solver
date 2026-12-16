#!/usr/bin/env python3
"""Read a VONE CAPTCHA PNG on stdin and print the 4-character answer.

No PyTorch: it runs the ONNX model with onnxruntime. The metadata sidecar
(``<model>.json``) supplies the alphabet and image size.

    python vone_standalone.py < captcha.png
    python vone_standalone.py --json < captcha.png   # {"text","confidence"}

Model lookup: --model, else ``vone.onnx`` next to this script/executable. The
metadata defaults to ``<model>.json``. Installed with
``pip install onnxruntime numpy pillow`` (no torch needed).
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def preprocess(image: Image.Image, width: int, height: int) -> np.ndarray:
    """Grayscale -> background threshold -> resize to height -> centre pad."""
    gray = image.convert("L")
    histogram = gray.histogram()
    background = histogram.index(max(histogram))
    threshold = max(background - 10, 50)
    gray = gray.point(lambda value: 255 if value > threshold else 0)
    scale = height / gray.height
    resized_width = max(1, int(gray.width * scale))
    gray = gray.resize((resized_width, height), Image.Resampling.NEAREST)
    canvas = Image.new("L", (width, height), 255)
    if resized_width > width:
        gray = gray.resize((width, height), Image.Resampling.NEAREST)
        canvas.paste(gray, (0, 0))
    else:
        canvas.paste(gray, ((width - resized_width) // 2, 0))
    return np.asarray(canvas, dtype=np.float32) / 255.0


def ctc_prefix_beam_decode(log_probs, blank=0, beam=16, max_len=None, top_k=1):
    """CTC prefix beam search with an optional hard output-length cap.

    ``log_probs`` is a (time, classes) array of log probabilities. Returns
    ``(prefix_indices, log_probability)``. The beam is grouped by prefix length,
    so candidates of every length survive pruning and ``max_len`` can force a
    fixed-length answer even when the greedy decode drops characters (the main
    VONE failure mode).
    """
    import numpy as np

    probs = np.asarray(log_probs, dtype=np.float64)
    _, classes = probs.shape
    neg_inf = -np.inf
    beams: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, neg_inf)}

    for t in range(probs.shape[0]):
        p_blank = probs[t, blank]
        nxt: dict[tuple[int, ...], list[float]] = {}

        def add(prefix, pb, pnb):
            entry = nxt.get(prefix)
            if entry is None:
                nxt[prefix] = [pb, pnb]
            else:
                entry[0] = np.logaddexp(entry[0], pb)
                entry[1] = np.logaddexp(entry[1], pnb)

        for prefix, (pb, pnb) in beams.items():
            total = np.logaddexp(pb, pnb)
            add(prefix, total + p_blank, neg_inf)
            last = prefix[-1] if prefix else None
            for c in range(classes):
                if c == blank:
                    continue
                p = probs[t, c]
                if c == last:
                    add(prefix, neg_inf, pnb + p)
                    if max_len is None or len(prefix) < max_len:
                        add(prefix + (c,), neg_inf, pb + p)
                elif max_len is None or len(prefix) < max_len:
                    add(prefix + (c,), neg_inf, total + p)

        by_len: dict[int, list] = {}
        for prefix, (pb, pnb) in nxt.items():
            by_len.setdefault(len(prefix), []).append(
                (float(np.logaddexp(pb, pnb)), prefix, pb, pnb)
            )
        beams = {}
        for items in by_len.values():
            items.sort(key=lambda item: item[0], reverse=True)
            for _, prefix, pb, pnb in items[:beam]:
                beams[prefix] = (pb, pnb)

    if not beams:
        return [], float(neg_inf) if top_k > 1 else ((), float(neg_inf))
    ranked = sorted(
        ((float(np.logaddexp(pb, pnb)), prefix) for prefix, (pb, pnb) in beams.items()),
        key=lambda item: item[0],
        reverse=True,
    )
    results = [(prefix, total) for total, prefix in ranked]
    if max_len is not None:
        exact = [(prefix, total) for prefix, total in results if len(prefix) == max_len]
        if exact:
            results = exact
    if top_k > 1:
        return results[:top_k]
    return results[0]


def locate_model(explicit: Path | None) -> Path:
    if explicit:
        return Path(explicit)
    if getattr(sys, "frozen", False):
        here = Path(sys.executable).resolve().parent
    else:
        here = Path(__file__).resolve().parent
    for candidate in (
        here / "vone.onnx",
        here / "clickcaptcha" / "models" / "vone.onnx",
    ):
        if candidate.is_file():
            return candidate
    return Path("vone.onnx")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--model", type=Path, help="vone.onnx (default: next to this script)"
    )
    parser.add_argument(
        "--meta", type=Path, help="metadata JSON (default: <model>.json)"
    )
    parser.add_argument("--json", action="store_true", help="print {text, confidence}")
    parser.add_argument("--beam", type=int, default=24)
    args = parser.parse_args(argv)

    data = sys.stdin.buffer.read()
    if not data:
        print("vone-solve: empty stdin (expected a PNG)", file=sys.stderr)
        return 2
    model_path = locate_model(args.model)
    meta_path = args.meta or Path(str(model_path) + ".json")
    if not model_path.is_file():
        print(f"vone-solve: model not found: {model_path}", file=sys.stderr)
        return 2
    if not meta_path.is_file():
        print(f"vone-solve: metadata not found: {meta_path}", file=sys.stderr)
        return 2
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    classes = meta.get("classes") or ["-"] + list(meta.get("charset", ""))
    width = int(meta.get("img_width", 200))
    height = int(meta.get("img_height", 60))

    try:
        import onnxruntime as ort
    except ImportError:
        print(
            "vone-solve: install onnxruntime (pip install onnxruntime)", file=sys.stderr
        )
        return 2
    try:
        image = Image.open(io.BytesIO(data))
    except Exception as exc:  # noqa: BLE001 - bad input
        print(f"vone-solve: cannot read image: {exc}", file=sys.stderr)
        return 2

    array = preprocess(image, width, height)[None, None, :, :].astype(np.float32)
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    logits = session.run(None, {input_name: array})[0]
    if logits.ndim == 3 and logits.shape[1] == 1:
        logits = logits[:, 0, :]
    prefix, score = ctc_prefix_beam_decode(logits, max_len=4, beam=max(1, args.beam))
    text = "".join(classes[index] for index in prefix)
    if not text:
        print("vone-solve: empty answer", file=sys.stderr)
        return 1
    confidence = float(np.exp(score / max(1, len(prefix))))
    if args.json:
        print(
            json.dumps(
                {"text": text, "confidence": round(confidence, 4)}, ensure_ascii=False
            )
        )
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
