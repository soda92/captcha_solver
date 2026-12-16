#!/usr/bin/env python3
"""CI 冒烟测试：发布版模型必须能持续解出一个小型图片集。

当准确率低于 MIN_ACCURACY 或置信度分数超出范围时测试失败，
从而即使在模型文件本身存放于 GitHub Releases 而非 git 仓库中时，
也能捕获预处理/解码回归。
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
