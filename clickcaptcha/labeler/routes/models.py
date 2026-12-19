"""VONE 模型评分卡 API（读取已保存的检查点及其 JSON 指标）。"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from flask import Blueprint, jsonify, request

BACKUP_SUFFIXES = (".prev.pth", ".candidate.pth", ".prior.pth", ".tmp")


def _dataset_counts(root: Path) -> dict:
    index = root / "datasets" / "vone" / "index.jsonl"
    try:
        rows = [
            json.loads(line)
            for line in index.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    except (OSError, ValueError):
        return {}
    return {
        "labeled": len(rows),
        "verified": sum(1 for row in rows if row.get("verified")),
    }


def _atrust_dataset_counts(root: Path) -> dict:
    index = root / "datasets" / "atrust" / "index.jsonl"
    try:
        rows = [
            json.loads(line)
            for line in index.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    except (OSError, ValueError):
        return {}
    usable = sum(
        1
        for row in rows
        if len(
            [
                box
                for box in row.get("boxes", [])
                if box.get("role") == "glyph"
            ]
        )
        == 6
    )
    return {
        "labeled": len(rows),
        "reviewed": sum(1 for row in rows if row.get("boxes_source") == "review"),
        "usable": usable,
    }


def _file_timestamp(path: Path) -> str:
    import time

    try:
        return time.strftime(
            "%Y-%m-%dT%H:%M:%S%z", time.localtime(path.stat().st_mtime)
        )
    except OSError:
        return ""


def _atrust_models(root: Path) -> dict:
    from ..proposal_detectors import resolve_proposal_yolo

    models_dir = root / "clickcaptcha" / "models"
    default_path = resolve_proposal_yolo(None)
    default_name = default_path.name if default_path else None
    detectors = []
    if models_dir.is_dir():
        for path in sorted(models_dir.glob("atrust_yolo*.pt")):
            if not path.is_file():
                continue
            evaluation = None
            eval_path = path.with_suffix(".eval.json")
            if eval_path.is_file():
                try:
                    evaluation = json.loads(eval_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    evaluation = None
            detectors.append(
                {
                    "id": path.name,
                    "name": path.stem,
                    "is_default": path.name == default_name,
                    "experimental": path.name != default_name,
                    "checkpoint_bytes": path.stat().st_size,
                    "generated_at": _file_timestamp(path),
                    "evaluation": evaluation,
                }
            )
    detectors.sort(key=lambda item: (not item["is_default"], item["id"]))

    background = {"present": False}
    background_path = models_dir / "atrust_backgrounds.npz"
    if background_path.is_file():
        background = {
            "present": True,
            "checkpoint_bytes": background_path.stat().st_size,
            "generated_at": _file_timestamp(background_path),
        }
        try:
            from ...backgrounds import load_background_model

            model = load_background_model(background_path)
            background.update(
                {
                    "templates": len(model.templates),
                    "counts": [template.count for template in model.templates],
                    "shapes": [
                        list(template.template.shape)
                        for template in model.templates
                    ],
                }
            )
        except Exception:  # noqa: BLE001 - 模型元信息尽力而为
            pass

    embedder = {"present": False}
    for name in ("embedder_ft.pt", "embedder.pt"):
        path = models_dir / name
        if not path.is_file():
            continue
        metrics = {}
        metrics_path = path.with_suffix(".json")
        if metrics_path.is_file():
            try:
                metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                metrics = {}
        embedder = {
            "present": True,
            "name": path.name,
            "active": name == "embedder_ft.pt",
            "checkpoint_bytes": path.stat().st_size,
            "generated_at": _file_timestamp(path),
            "metrics": metrics if isinstance(metrics, dict) else {},
        }
        break
    return {
        "models": detectors,
        "background": background,
        "embedder": embedder,
        "dataset": _atrust_dataset_counts(root),
    }


def register_model_routes(app, fail) -> None:
    blueprint = Blueprint("model_api", __name__)

    @blueprint.get("/api/atrust/models")
    def api_atrust_models():
        root = Path(__file__).resolve().parents[3]
        return jsonify(_atrust_models(root))

    @blueprint.post("/api/atrust/models/evaluate")
    def api_atrust_model_evaluate():
        root = Path(__file__).resolve().parents[3]
        payload = request.get_json(silent=True) or {}
        model_id = str(payload.get("model", "")).strip()
        if (
            not model_id
            or Path(model_id).name != model_id
            or not model_id.startswith("atrust_yolo")
            or not model_id.endswith(".pt")
        ):
            return fail(400, "invalid model id", "invalid_model")
        model_path = root / "clickcaptcha" / "models" / model_id
        if not model_path.is_file():
            return fail(404, "model not found", "model_not_found")
        samples_root = root / "datasets"
        if not (samples_root / "atrust" / "index.jsonl").is_file():
            return fail(404, "aTrust dataset snapshot not found", "dataset_not_found")
        try:
            from ...pipeline import evaluate_pipeline

            result = evaluate_pipeline(
                samples_root,
                "atrust",
                model_path=model_path,
                split="val",
            )
        except Exception as exc:  # noqa: BLE001 - 模型评估边界
            return fail(503, str(exc), "evaluation_failed")
        evaluation = {
            "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "split": result.get("split", "val"),
            "val_images": result.get("images", 0),
            "detector_recall": result.get("detector_recall", 0.0),
            "exact_six_rate": result.get("candidates_exact_six_rate", 0.0),
            "point_accuracy": result.get("point_accuracy", 0.0),
            "exact_rate": result.get("exact_rate", 0.0),
            "median_error_px": result.get("median_error_px", 0.0),
            "tolerance_px": result.get("tolerance_px", 15.0),
        }
        try:
            model_path.with_suffix(".eval.json").write_text(
                json.dumps(evaluation, indent=2), encoding="utf-8"
            )
        except OSError:
            pass
        data = _atrust_models(root)
        return jsonify(
            {
                "ok": True,
                "model": model_id,
                "evaluation": evaluation,
                "models": data["models"],
            }
        )

    @blueprint.get("/api/vone/models")
    def api_vone_models():
        root = Path(__file__).resolve().parents[3]
        models_dir = root / "clickcaptcha" / "models"
        items = []
        if models_dir.is_dir():
            for path in sorted(models_dir.rglob("*.pth")):
                if path.name.endswith(BACKUP_SUFFIXES):
                    continue
                meta_path = path.with_suffix(".json")
                if not meta_path.is_file():
                    continue
                try:
                    metrics = json.loads(meta_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if not isinstance(metrics, dict):
                    continue
                if not any(
                    key in metrics
                    for key in ("val_images", "images", "beam_exact", "exact", "char_accuracy")
                ):
                    continue
                rel = path.relative_to(models_dir).as_posix()
                val_sha = metrics.get("val_sha256") or []
                split_group = (
                    hashlib.sha256(
                        "\n".join(str(value) for value in val_sha).encode()
                    ).hexdigest()[:10]
                    if val_sha
                    else None
                )
                onnx_path = path.with_suffix(".onnx")
                is_production = rel == "vone.pth"
                items.append(
                    {
                        "id": rel,
                        "name": path.stem,
                        "group": path.parent.name if path.parent != models_dir else "production",
                        "is_production": is_production,
                        "arch": str(
                            metrics.get("arch")
                            or ("bilstm" if is_production else "unknown")
                        ),
                        "generated_at": metrics.get("generated_at", ""),
                        "val_images": metrics.get("val_images", metrics.get("images")),
                        "train_images": metrics.get("train_images"),
                        "exact": metrics.get("exact"),
                        "char_accuracy": metrics.get("char_accuracy"),
                        "beam_exact": metrics.get("beam_exact"),
                        "beam_char_accuracy": metrics.get("beam_char_accuracy"),
                        "epochs": metrics.get("epochs"),
                        "best_epoch": metrics.get("best_epoch"),
                        "lr": metrics.get("lr"),
                        "warmup_epochs": metrics.get("warmup_epochs"),
                        "dropout": metrics.get("dropout"),
                        "augment": metrics.get("augment"),
                        "split_seed": metrics.get("split_seed", metrics.get("seed")),
                        "init_seed": metrics.get("init_seed", metrics.get("seed")),
                        "collapsed": bool(metrics.get("collapsed")),
                        "split_group": split_group,
                        "checkpoint_bytes": path.stat().st_size,
                        "onnx_bytes": (
                            onnx_path.stat().st_size if onnx_path.is_file() else None
                        ),
                    }
                )
        items.sort(
            key=lambda item: (
                not item["is_production"],
                -(item.get("beam_exact") if item.get("beam_exact") is not None else -1),
                item["id"],
            )
        )
        return jsonify(
            {
                "models": items,
                "dataset": _dataset_counts(root),
            }
        )

    app.register_blueprint(blueprint)
