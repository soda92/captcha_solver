"""已标注样本的 Review API（列表、图像、框编辑、改标签、删除/回队列）。"""

from __future__ import annotations

import shutil
from pathlib import Path

from flask import Blueprint, Response, jsonify, request
from PIL import Image

from ... import backgrounds
from ..box_suggestions import evaluate_saved_click_suggestion
from ..boxes import (
    normalize_boxes,
    normalize_prompt_chars,
    propose_boxes,
)
from ..config import image_suffix, inbox_images
from ..geometry import dedupe_glyph_boxes
from ..proposal_detectors import resolve_proposal_yolo
from ..services.audit import audit_event, point_distances
from ..store import (
    load_index,
    rewrite_index,
    sanitize_code,
    update_boxes,
    update_label,
)


def register_review_routes(
    app, fail, *, current_context, logger, clear_predictions=None
) -> None:
    blueprint = Blueprint("review_api", __name__)

    def clear_cache() -> None:
        if clear_predictions is not None:
            clear_predictions()

    @blueprint.get("/api/labeled/list")
    def api_labeled_list():
        context = current_context()
        default_kind = "text" if context.provider == "vone" else "click"
        entries = []
        for entry in load_index(context.sample_root, context.provider):
            item = {
                **{k: v for k, v in entry.items() if not k.startswith("_")},
                "kind": entry.get("kind") or default_kind,
            }
            outcome, outcomes = evaluate_saved_click_suggestion(entry)
            if outcome is not None:
                item["suggestion_outcome"] = outcome
            if outcomes is not None:
                item["suggestion_point_outcomes"] = outcomes
            entries.append(item)
        return jsonify({"entries": entries})

    @blueprint.get("/api/labeled/image")
    def api_labeled_image():
        context = current_context()
        sha = request.args.get("sha", "")
        entries = load_index(context.sample_root, context.provider)
        entry = next((e for e in entries if str(e.get("image_sha256")) == sha), None)
        if not entry or not entry.get("_file"):
            return fail(404, "sample not found", "sample_not_found")
        if request.args.get("clean") in ("1", "true", "yes"):
            model = backgrounds.load_default_background_model()
            if model is not None:
                try:
                    import cv2

                    image = cv2.imread(str(entry["_file"]), cv2.IMREAD_COLOR)
                    rgba, template = backgrounds.transparent_image(image, model)
                    if rgba is not None and template is not None:
                        ok, encoded = cv2.imencode(".png", rgba)
                        if ok:
                            return Response(encoded.tobytes(), mimetype="image/png")
                except Exception:  # noqa: BLE001 - 清理失败时回退原图
                    pass
        data = Path(entry["_file"]).read_bytes()
        content_type = "image/jpeg" if image_suffix(data) == "jpg" else "image/png"
        return Response(data, mimetype=content_type)

    @blueprint.post("/api/labeled/detect-boxes")
    def api_labeled_detect_boxes():
        payload = request.get_json(silent=True) or {}
        context = current_context(payload)
        if context.mode != "click":
            return fail(
                400,
                "box detection is only available in click mode",
                "box_mode_only",
            )
        sha = str(payload.get("sha", "")).strip()
        if not sha:
            return fail(400, "sha is required", "invalid_input")
        entry = next(
            (
                item
                for item in load_index(context.sample_root, context.provider)
                if str(item.get("image_sha256")) == sha
            ),
            None,
        )
        if not entry or not entry.get("_file"):
            return fail(404, "sample not found", "sample_not_found")
        image_path = Path(entry["_file"])
        detector_model = payload.get("model")
        if detector_model is not None:
            detector_model = str(detector_model).strip() or None
        if detector_model and resolve_proposal_yolo(detector_model) is None:
            return fail(400, "unknown detector model", "invalid_model")
        points = payload.get("points")
        if not isinstance(points, list) or not points:
            points = entry.get("points") or []
        try:
            result = propose_boxes(
                image_path,
                points,
                detector_model=detector_model,
            )
            audit_event(
                logger,
                "click_boxes_detected",
                provider=context.provider,
                sha=sha,
                model=result.get("detector_model") or detector_model,
                points=points,
                prompt=len(result.get("prompt_boxes") or []),
                target=len(result.get("target_boxes") or []),
                glyph=len(result.get("glyph_boxes") or []),
            )
            return jsonify(result)
        except Exception as exc:  # noqa: BLE001 - cv2/模型边界
            return fail(503, str(exc))

    @blueprint.post("/api/labeled/boxes")
    def api_labeled_boxes():
        payload = request.get_json(silent=True) or {}
        context = current_context(payload)
        if context.mode != "click":
            return fail(
                400,
                "box editing is only available in click mode",
                "box_mode_only",
            )
        sha = str(payload.get("sha", ""))
        if not sha:
            return fail(400, "sha is required", "invalid_input")
        entries = load_index(context.sample_root, context.provider)
        entry = next((e for e in entries if str(e.get("image_sha256")) == sha), None)
        if not entry or not entry.get("_file"):
            return fail(404, "sample not found", "sample_not_found")
        image_path = Path(entry["_file"])
        try:
            with Image.open(image_path) as image:
                width, height = image.size
        except Exception as exc:  # noqa: BLE001 - 损坏/缺失的图像
            return fail(404, f"cannot read sample image: {exc}")
        boxes = dedupe_glyph_boxes(
            normalize_boxes(payload.get("boxes") or [], width, height)
        )
        if not boxes:
            return fail(400, "expected at least one box", "invalid_boxes")
        raw_points = payload.get("points")
        points: list[list[int]] | None = None
        if raw_points is not None:
            if not isinstance(raw_points, list) or not 1 <= len(raw_points) <= 10:
                return fail(400, "expected 1..10 points", "invalid_points")
            points = []
            for item in raw_points:
                if not isinstance(item, (list, tuple)) or len(item) < 2:
                    return fail(400, "invalid point", "invalid_points")
                try:
                    x = round(float(item[0]))
                    y = round(float(item[1]))
                except (TypeError, ValueError):
                    return fail(400, "invalid point", "invalid_points")
                if not (0 <= x < width and 0 <= y < height):
                    return fail(400, "point outside image", "invalid_points")
                points.append([x, y])
        prompt_chars = normalize_prompt_chars(payload.get("prompt_chars") or [])
        try:
            photo_start = int(payload.get("photo_start") or 0)
        except (TypeError, ValueError):
            photo_start = int(entry.get("photo_start") or 0)
        if photo_start <= 0:
            photo_start = int(entry.get("photo_start") or 0)
        previous_points = entry.get("points") or []
        previous_outcome, _previous_outcomes = evaluate_saved_click_suggestion(entry)
        try:
            updated = update_boxes(
                context.sample_root,
                context.provider,
                sha,
                boxes=boxes,
                prompt_chars=prompt_chars,
                photo_start=photo_start,
                points=points,
            )
        except OSError as exc:
            return fail(500, str(exc))
        if updated is None:
            return fail(404, "sample not found in index", "sample_not_found")
        current_points = points if points is not None else previous_points
        suggestion_points = entry.get("suggestion_points") or []
        audit_event(
            logger,
            "click_boxes_saved",
            provider=context.provider,
            sha=sha,
            model=entry.get("suggestion_model"),
            previous_points=previous_points,
            points=current_points,
            moved_px=point_distances(current_points, previous_points),
            suggestion_points=suggestion_points,
            suggestion_moved_px=point_distances(current_points, suggestion_points),
            previous_outcome=previous_outcome,
            outcome=updated.get("suggestion_outcome"),
            point_outcomes=updated.get("suggestion_point_outcomes"),
            boxes=len(boxes),
        )
        return jsonify({"ok": True, "entry": updated})

    @blueprint.post("/api/labeled/correct")
    def api_correct():
        payload = request.get_json(silent=True) or {}
        context = current_context(payload)
        sha = str(payload.get("sha", ""))
        label = sanitize_code(str(payload.get("label", "")))
        if not sha or not label:
            return fail(400, "sha and label are required", "invalid_input")
        entries = load_index(context.sample_root, context.provider)
        entry = next((e for e in entries if str(e.get("image_sha256")) == sha), None)
        if not entry:
            return fail(404, "sample not found", "sample_not_found")
        if entry.get("verified"):
            return fail(409, "verified samples keep their label", "verified_locked")
        try:
            updated = update_label(context.sample_root, context.provider, sha, label)
        except OSError as exc:
            return fail(500, str(exc))
        if updated is None:
            return fail(404, "sample not found in index", "sample_not_found")
        clear_cache()
        return jsonify({"ok": True, "label": label})

    def review_action(kind: str, payload: dict):
        context = current_context(payload)
        sha = str(payload.get("sha", ""))
        entries = load_index(context.sample_root, context.provider)
        entry = next((e for e in entries if str(e.get("image_sha256")) == sha), None)
        if not entry or not entry.get("_file"):
            return fail(404, "sample not found", "sample_not_found")
        source = Path(entry["_file"])
        try:
            if kind == "delete":
                source.unlink()
            else:
                data = source.read_bytes()
                suffix = image_suffix(data) or source.suffix.lstrip(".") or "png"
                target = context.inbox / f"relabel-{sha[:12]}.{suffix}"
                shutil.move(str(source), str(target))
            rewrite_index(context.sample_root, context.provider, sha)
        except OSError as exc:
            return fail(500, str(exc))
        return jsonify(
            {"ok": True, "remaining": len(inbox_images(context.inbox))}
        )

    @blueprint.post("/api/labeled/delete")
    def api_delete():
        payload = request.get_json(silent=True) or {}
        clear_cache()
        return review_action("delete", payload)

    @blueprint.post("/api/labeled/relabel")
    def api_relabel():
        payload = request.get_json(silent=True) or {}
        clear_cache()
        return review_action("relabel", payload)

    app.register_blueprint(blueprint)
