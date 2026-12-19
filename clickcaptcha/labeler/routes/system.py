"""系统状态、统计、抓取开关与校准信息路由。"""

from __future__ import annotations

from flask import Blueprint, jsonify, request

from ..config import save_paused
from ..evaluation import load_calibration


def register_system_routes(
    app,
    fail,
    *,
    current_context,
    contexts,
    describe,
    cooldown,
    stats_fn,
) -> None:
    blueprint = Blueprint("system_api", __name__)

    @blueprint.get("/api/state")
    def api_state():
        context = current_context()
        data = describe(context)
        data["cooldown"] = cooldown(context)
        data["providers"] = [describe(item) for item in contexts]
        return jsonify(data)

    @blueprint.get("/api/stats")
    def api_stats():
        context = current_context()
        payload = stats_fn(
            context.sample_root,
            context.provider,
            context.inbox,
            context.fetcher,
            context.prefetch,
        )
        payload["paused"] = context.paused
        payload["cooldown"] = cooldown(context)
        payload["provider"] = context.provider
        return jsonify(payload)

    @blueprint.post("/api/fetch")
    def api_fetch():
        payload = request.get_json(silent=True) or {}
        context = current_context(payload)
        paused = bool(payload.get("paused"))
        try:
            save_paused(context.inbox, paused)
        except OSError as exc:
            return fail(500, str(exc), "storage_error")
        context.paused = paused
        return jsonify({"paused": context.paused, "provider": context.provider})

    @blueprint.get("/api/calibration")
    def api_calibration():
        return jsonify({"calibration": load_calibration()})

    app.register_blueprint(blueprint)
