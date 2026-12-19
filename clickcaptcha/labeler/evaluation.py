"""数据集导出、求解器评估和置信度校准。"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .config import calibration_path
from .store import load_index

CALIBRATION_NAME = "calibration.json"
EVAL_TOLERANCE = 15.0


def load_calibration() -> dict | None:
    try:
        return json.loads(calibration_path().read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def save_calibration(payload: dict) -> None:
    path = calibration_path()
    tmp = path.with_name(".calibration.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.chmod(tmp, 0o600)
    tmp.replace(path)


def compare_points(
    expected: list[list[int]],
    predicted: list[list[int]],
    tolerance: float = EVAL_TOLERANCE,
) -> dict:
    """计算每个点的距离，并判断预测结果是否可接受。"""
    if len(expected) != len(predicted):
        return {"errors": [], "exact": False}
    errors = [round(math.dist(p, q), 1) for p, q in zip(predicted, expected)]
    return {
        "errors": errors,
        "exact": bool(errors) and all(e <= tolerance for e in errors),
    }


def _load_solver():
    """延迟导入 OpenCV 求解器，使标注功能在没有安装该可选依赖时也能使用。"""
    from clickcaptcha.solver import solve_image

    return solve_image


_CLICK_MODEL_CACHE: dict[str, object] = {}


def _load_click_model():
    """加载并缓存当前 aTrust YOLO 检测器。"""
    from clickcaptcha.pipeline import default_model_path, load_yolo

    path = default_model_path()
    if not path.is_file():
        raise FileNotFoundError(f"YOLO model not found: {path}")
    key = f"{path}:{path.stat().st_mtime_ns}"
    if key not in _CLICK_MODEL_CACHE:
        _CLICK_MODEL_CACHE.clear()
        _CLICK_MODEL_CACHE[key] = load_yolo(path)
    return _CLICK_MODEL_CACHE.get(key), path.name


def _predict_click_with_model(image_path: Path) -> tuple[dict, str]:
    """运行当前 YOLO + 背景清理 + embedder 端到端流水线。"""
    from clickcaptcha.pipeline import solve_image

    model, model_name = _load_click_model()
    result = solve_image(image_path, model)
    return result, model_name


def predict_sample(image_path: Path, expected: list[list[int]]) -> dict:
    """对单个已标注样本运行当前模型流水线，并与保存的点进行比较。"""
    try:
        result, model_name = _predict_click_with_model(image_path)
    except Exception:  # noqa: BLE001 - YOLO 不可用时退回模板匹配基线
        solve = _load_solver()
        result = solve(image_path)
        model_name = "template"
    comparison = compare_points(expected, result.get("coordinates") or [])
    return {
        "coordinates": result.get("coordinates") or [],
        "confidence": result.get("confidence", 0.0),
        "details": result.get("details") or [],
        "errors": comparison["errors"],
        "exact": comparison["exact"],
        "tolerance": EVAL_TOLERANCE,
        "model": model_name,
        "point_confidences": result.get("point_confidences") or [],
        "conflicts": result.get("conflicts") or [],
    }


def _edit_distance(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(
                min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb))
            )
        previous = current
    return previous[-1]


_TEXT_MODEL_CACHE: dict = {}


def _load_text_model():
    """加载（并缓存）VONE 检查点；文件发生变化时重新加载。"""
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - 训练可选依赖
        raise ImportError("torch not installed (uv sync --extra click)") from exc
    from solver.ml_solver import build_crnn
    from solver.utils import ImgUtil

    model_path = Path(__file__).resolve().parents[1] / "models" / "vone.pth"
    if not model_path.is_file():
        raise FileNotFoundError("no VONE model yet; train one first")
    stat = model_path.stat()
    key = (str(model_path), stat.st_mtime, stat.st_size)
    cached = _TEXT_MODEL_CACHE.get(key)
    if cached is not None:
        return cached
    checkpoint = torch.load(model_path, map_location="cpu")
    model = build_crnn(checkpoint.get("arch", "crnn"), len(checkpoint["classes"]))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    util = ImgUtil((checkpoint.get("img_width", 100), checkpoint.get("img_height", 32)))
    _TEXT_MODEL_CACHE.clear()
    _TEXT_MODEL_CACHE[key] = (model, util, checkpoint)
    return model, util, checkpoint


def predict_text_sample(image_path: Path, label: str = "") -> dict:
    """对单个文本样本运行训练好的 VONE CRNN（不区分大小写）。"""
    try:
        import numpy as np
        import torch
    except ImportError as exc:  # pragma: no cover - 训练可选依赖
        raise ImportError("torch not installed (uv sync --extra click)") from exc

    from solver.ml_solver import ctc_prefix_beam_decode

    model, util, checkpoint = _load_text_model()
    image = util.preprocess(image_path)
    array = np.asarray(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array)[None, None]
    with torch.no_grad():
        logits = model(tensor)[:, 0, :].cpu().numpy()
    classes = checkpoint["classes"]
    candidates = ctc_prefix_beam_decode(logits, max_len=4, beam=24, top_k=2)
    prefix, score = candidates[0]
    text = "".join(classes[i] for i in prefix)
    margin = float(score - candidates[1][1]) if len(candidates) > 1 else 0.0
    expected = label.strip()
    distance = _edit_distance(text.upper(), expected.upper())
    return {
        "text": text,
        "label": expected,
        "exact": bool(expected) and text.upper() == expected.upper(),
        "distance": distance,
        "characters": len(expected),
        "confidence": round(float(score) / 4.0, 3),
        "margin": round(margin, 3),
    }


def predict_text_batch(
    items: list[tuple[Path, str]], batch_size: int = 32
) -> list[dict | None]:
    """批量评分多个文本样本，返回与输入一一对应的预测字典。"""
    if not items:
        return []
    try:
        import numpy as np
        import torch
    except ImportError as exc:  # pragma: no cover - 训练可选依赖
        raise ImportError("torch not installed (uv sync --extra click)") from exc

    from solver.ml_solver import ctc_prefix_beam_decode

    model, util, checkpoint = _load_text_model()
    classes = checkpoint["classes"]
    results: list[dict | None] = [None] * len(items)
    pending: list[tuple[int, torch.Tensor]] = []
    for index, (image_path, label) in enumerate(items):
        try:
            image = util.preprocess(image_path)
            array = np.asarray(image, dtype=np.float32) / 255.0
            pending.append((index, torch.from_numpy(array)[None, :, :]))
        except Exception:  # noqa: BLE001 - 跳过损坏样本
            continue
    with torch.no_grad():
        for start in range(0, len(pending), batch_size):
            chunk = pending[start : start + batch_size]
            images = torch.stack([tensor for _, tensor in chunk])
            logits = model(images).cpu().numpy()  # (T, B, C)
            for offset, (index, _tensor) in enumerate(chunk):
                label = items[index][1].strip()
                candidates = ctc_prefix_beam_decode(
                    logits[:, offset, :], max_len=4, beam=24, top_k=2
                )
                prefix, score = candidates[0]
                text = "".join(classes[i] for i in prefix)
                margin = (
                    float(score - candidates[1][1]) if len(candidates) > 1 else 0.0
                )
                results[index] = {
                    "text": text,
                    "label": label,
                    "exact": bool(label) and text.upper() == label.upper(),
                    "distance": _edit_distance(text.upper(), label.upper()),
                    "characters": len(label),
                    "confidence": round(float(score) / 4.0, 3),
                    "margin": round(margin, 3),
                }
    return results


def export_click_dataset(samples_root: Path, provider: str, dest: Path) -> int:
    """写出评估器数据集（images/ + labels.jsonl）；返回样本数量。"""
    entries = [
        e
        for e in load_index(samples_root, provider)
        if (e.get("kind") or "click") == "click" and e.get("points") and e.get("_file")
    ]
    images = dest / "images"
    images.mkdir(parents=True, exist_ok=True)
    lines = []
    for index, entry in enumerate(entries):
        source = Path(entry["_file"])
        target = images / f"{provider}__{index:04d}{source.suffix or '.png'}"
        shutil.copyfile(source, target)
        lines.append(
            json.dumps(
                {
                    "image": str(target.relative_to(dest)),
                    "points": entry.get("points") or [],
                    "width": entry.get("width") or 0,
                    "height": entry.get("height") or 0,
                    "kind": "click",
                    "provider": entry.get("provider") or provider,
                    "gateway": entry.get("gateway", ""),
                    "profile": entry.get("profile", ""),
                    "rejected": False,
                },
                ensure_ascii=False,
            )
        )
    (dest / "labels.jsonl").write_text("\n".join(lines) + ("\n" if lines else ""))
    return len(entries)


def run_evaluation(samples_root: Path, provider: str) -> str:
    with tempfile.TemporaryDirectory(prefix="click-eval-") as tmp:
        count = export_click_dataset(samples_root, provider, Path(tmp))
        if count == 0:
            raise ValueError("no confirmed click samples to evaluate")
        result = subprocess.run(
            [sys.executable, "-m", "clickcaptcha.evaluate", "--dataset", tmp],
            cwd=str(Path(__file__).resolve().parent.parent.parent),
            capture_output=True,
            text=True,
            timeout=900,
        )
        output = (result.stdout or "") + (result.stderr or "")
        if result.returncode != 0:
            raise RuntimeError(output.strip() or f"evaluate exited {result.returncode}")
        return output.strip()


def run_pipeline_evaluation(
    samples_root: Path,
    provider: str,
    *,
    split: str = "val",
) -> str:
    """运行 YOLO 检测器 + 模板匹配器的端到端评估。"""
    from clickcaptcha.pipeline import evaluate_pipeline, format_report

    result = evaluate_pipeline(samples_root, provider, split=split)
    return format_report(result)


def calibrate(samples_root: Path, provider: str) -> dict:
    from clickcaptcha.solver import solve_image  # 需要可选的 cv2 依赖

    entries = [
        e
        for e in load_index(samples_root, provider)
        if (e.get("kind") or "click") == "click" and e.get("points") and e.get("_file")
    ]
    if not entries:
        raise ValueError("no confirmed click samples to calibrate on")

    results: list[tuple[float, bool]] = []
    for entry in entries:
        try:
            payload = solve_image(Path(entry["_file"]))
        except Exception:  # noqa: BLE001 - 单个损坏样本不应中断校准
            results.append((0.0, False))
            continue
        comparison = compare_points(entry["points"], payload["coordinates"])
        results.append((float(payload["confidence"]), comparison["exact"]))

    lines = [f"calibration samples: {len(results)}", ""]
    table = []
    best = None
    for step in range(20):
        threshold = step / 20
        accepted = [ok for confidence, ok in results if confidence >= threshold]
        coverage = len(accepted) / len(results)
        precision = (sum(accepted) / len(accepted)) if accepted else 0.0
        score = precision * coverage
        table.append(
            {
                "threshold": round(threshold, 2),
                "coverage": round(coverage, 3),
                "precision": round(precision, 3),
            }
        )
        lines.append(
            f"threshold {threshold:.2f}: coverage {coverage:.0%}, precision {precision:.0%}"
        )
        if best is None or score > best["score"]:
            best = {
                "score": score,
                "threshold": round(threshold, 2),
                "coverage": round(coverage, 3),
                "precision": round(precision, 3),
            }
    calibration = {
        "threshold": best["threshold"] if best else 0.0,
        "coverage": best["coverage"] if best else 0.0,
        "precision": best["precision"] if best else 0.0,
        "samples": len(results),
        "tolerance_px": EVAL_TOLERANCE,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    save_calibration(calibration)
    lines.append("")
    lines.append(
        f"chosen threshold {calibration['threshold']:.2f} "
        f"(coverage {calibration['coverage']:.0%}, precision {calibration['precision']:.0%})"
    )
    return {"calibration": calibration, "output": "\n".join(lines), "table": table}
