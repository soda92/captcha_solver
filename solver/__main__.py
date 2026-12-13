"""Command-line entry point: ``python -m solver [--model PATH] [IMAGE|-]``.

Reads an image file or stdin, prints only the decoded answer on stdout, and
exits non-zero when the model is missing or the answer is unusable, so it can
be used directly as a CAPTCHA solver command.
"""

import argparse
import io
import json
import os
import sys

from solver.onnx_solver import ONNXSolver


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m solver",
        description="Solve a CAPTCHA image with the ONNX model.",
    )
    parser.add_argument(
        "image",
        nargs="?",
        default="-",
        help="image path, or - to read the image from stdin (default)",
    )
    parser.add_argument(
        "--model",
        default="model.onnx",
        help="ONNX model path (default: %(default)s)",
    )
    parser.add_argument(
        "--vocab",
        choices=["alphanumeric", "math"],
        default="alphanumeric",
        help="character set of the model (default: %(default)s)",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=float(os.environ.get("CAPTCHA_MIN_CONFIDENCE", "0") or 0),
        help="exit non-zero when the weakest character is below this probability "
        "(env: CAPTCHA_MIN_CONFIDENCE, default 0)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help='print {"answer":..., "confidence":...} instead of the bare answer',
    )
    args = parser.parse_args(argv)

    solver = ONNXSolver(args.model, vocab_type=args.vocab)

    if args.image == "-":
        data = sys.stdin.buffer.read()
        if not data:
            print("no image data on stdin", file=sys.stderr)
            return 2
        source = io.BytesIO(data)
    else:
        source = args.image

    answer, confidence = solver.solve_detailed(source)
    if not answer or answer.startswith("ERROR"):
        print(answer or "empty answer", file=sys.stderr)
        return 1
    if confidence < args.min_confidence:
        print(
            f"low confidence {confidence:.3f} < {args.min_confidence:.3f}",
            file=sys.stderr,
        )
        return 1
    if args.json:
        print(json.dumps({"answer": answer, "confidence": confidence}))
    else:
        print(answer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
