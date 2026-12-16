#!/usr/bin/env python3
"""CI smoke test: the released model must keep solving a small image set.

Fails when accuracy drops below MIN_ACCURACY or when a confidence score is out
of range, catching preprocessing/decode regressions even though the model file
itself lives in GitHub Releases rather than in git.
"""

import sys
from pathlib import Path

from solver.onnx_solver import ONNXSolver

MIN_ACCURACY = 0.85
SUFFIXES = {".jpeg", ".jpg", ".png"}


def main() -> int:
    data_dir = Path("tests/data")
    files = sorted(p for p in data_dir.iterdir() if p.suffix.lower() in SUFFIXES)
    if not files:
        print(f"no images in {data_dir}", file=sys.stderr)
        return 1

    solver = ONNXSolver("model.onnx")
    correct = 0
    for path in files:
        expected = path.stem.upper()
        answer, confidence = solver.solve_detailed(str(path))
        ok = answer == expected
        correct += int(ok)
        print(
            f"{path.name:<14} expected={expected:<5} got={answer:<5} "
            f"conf={confidence:.3f} {'OK' if ok else 'FAIL'}"
        )
        if not 0.0 <= confidence <= 1.0:
            print(f"confidence out of range: {confidence}", file=sys.stderr)
            return 1

    accuracy = correct / len(files)
    print(
        f"accuracy: {correct}/{len(files)} ({accuracy:.1%}); floor {MIN_ACCURACY:.0%}"
    )
    return 0 if accuracy >= MIN_ACCURACY else 1


if __name__ == "__main__":
    raise SystemExit(main())
