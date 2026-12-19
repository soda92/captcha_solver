"""训练任务的 HTTP 路由（从 labeler/web.py 拆出）。"""

from __future__ import annotations

import json
from pathlib import Path

from flask import Blueprint, jsonify, request

from ...trainer.jobs import (
    parse_compare_selection,
    parse_optional_seed_list,
    training_job,
)


def register_train_routes(app, fail) -> None:
    blueprint = Blueprint("train_api", __name__)
    @blueprint.post("/api/train")
    def api_train():
        payload = request.get_json(silent=True) or {}
        mode = str(payload.get("mode", "synthetic"))
        if mode not in ("synthetic", "finetune", "detector", "vone", "compare_vone"):
            return fail(
                400,
                "mode must be synthetic, finetune, detector, vone or compare_vone",
                "training_bad_mode",
            )
        try:
            steps = int(payload.get("steps", 800) or 800)
            batch = int(payload.get("batch", 32) or 32)
        except (TypeError, ValueError):
            return fail(400, "steps/batch must be integers", "training_bad_params")
        if not 1 <= steps <= 40000 or not 1 <= batch <= 128:
            return fail(400, "steps must be 1..40000 and batch 1..128", "training_bad_params")
        arches_arg = seeds_arg = None
        compare_options = {}
        if mode == "compare_vone":
            try:
                arches_arg, seeds_arg = parse_compare_selection(
                    payload.get("arches"), payload.get("seeds")
                )
                lr = float(payload.get("lr", 0.001))
                warmup_epochs = int(payload.get("warmup_epochs", 0))
                dropout = float(payload.get("dropout", 0.0))
                lr_schedule = str(payload.get("lr_schedule", "constant"))
                split_seeds = parse_optional_seed_list(
                    payload.get("split_seeds"), "split_seeds"
                )
                init_seeds = parse_optional_seed_list(
                    payload.get("init_seeds"), "init_seeds"
                )
            except (TypeError, ValueError) as exc:
                return fail(400, str(exc), "training_bad_params")
            if not 0 < lr <= 0.1:
                return fail(400, "lr must be in (0, 0.1]", "training_bad_params")
            if not 0 <= warmup_epochs <= 1000:
                return fail(400, "warmup_epochs must be 0..1000", "training_bad_params")
            if not 0 <= dropout < 1:
                return fail(400, "dropout must be in [0, 1)", "training_bad_params")
            if lr_schedule not in ("constant", "cosine"):
                return fail(400, "lr_schedule must be constant or cosine", "training_bad_params")
            compare_options = {
                "lr": lr,
                "warmup_epochs": warmup_epochs,
                "dropout": dropout,
                "augment": bool(payload.get("augment", False)),
                "lr_schedule": lr_schedule,
                "split_seeds": split_seeds,
                "init_seeds": init_seeds,
            }
        if not training_job.start(
            mode,
            steps,
            batch,
            arches=arches_arg,
            seeds=seeds_arg,
            **compare_options,
        ):
            return fail(
                409,
                "training already running, or the model to fine-tune is missing",
                "training_busy",
            )
        response = {
            "started": True,
            "mode": mode,
            "steps": steps,
            "batch": batch,
        }
        if mode == "compare_vone":
            response.update({"arches": arches_arg, "seeds": seeds_arg})
            response.update(compare_options)
        return jsonify(response)

    @blueprint.post("/api/train/stop")
    def api_train_stop():
        return jsonify({"stopped": training_job.stop()})

    @blueprint.get("/api/train/status")
    def api_train_status():
        return jsonify(training_job.status())

    @blueprint.get("/api/train/metrics")
    def api_train_metrics():
        path = Path(__file__).resolve().parents[1] / "models" / "vone.json"
        try:
            return jsonify(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            return jsonify({})


    @blueprint.get("/api/train/comparisons")
    def api_train_comparisons():
        root = Path(__file__).resolve().parents[3]
        models = root / "clickcaptcha" / "models"
        comparisons = []
        for path in sorted(
            models.glob("compare-*/comparison.json"),
            key=lambda item: item.stat().st_mtime,
            reverse=True,
        ):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            comparisons.append(
                {
                    "name": path.parent.name,
                    "generated_at": data.get("generated_at", ""),
                    "config": data.get("config", {}),
                    "summary": data.get("summary", {}),
                    "rows": data.get("rows", []),
                }
            )
        dataset = {}
        index = root / "datasets" / "vone" / "index.jsonl"
        try:
            rows = [
                json.loads(line)
                for line in index.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            dataset = {
                "labeled": len(rows),
                "verified": sum(1 for row in rows if row.get("verified")),
            }
        except (OSError, ValueError):
            pass
        return jsonify({"comparisons": comparisons[:6], "dataset": dataset})

    app.register_blueprint(blueprint)
