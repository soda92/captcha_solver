"""VONE 模型评分卡 API（读取已保存的检查点及其 JSON 指标）。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from flask import Blueprint, jsonify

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


def register_model_routes(app, fail) -> None:
    blueprint = Blueprint("model_api", __name__)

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
