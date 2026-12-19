"""Flask 应用工厂、JSON API 以及 SPA 静态资源服务。"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import math
import shutil
import threading
from dataclasses import dataclass
from pathlib import Path

from flask import Flask, Response, jsonify, request, send_from_directory
from PIL import Image

from .. import backgrounds
from .boxes import (
    boxes_from_proposal,
    evaluate_saved_click_suggestion,
    normalize_boxes,
    normalize_click_suggestion,
    normalize_prompt_chars,
    propose_boxes,
)
from .geometry import dedupe_glyph_boxes
from .config import (
    fetch_records,
    gateway_index,
    image_suffix,
    inbox_images,
    load_fetch_state,
    load_paused,
    save_paused,
)
from .evaluation import (
    calibrate,
    load_calibration,
    predict_sample,
    predict_text_batch,
    predict_text_sample,
    run_evaluation,
    run_pipeline_evaluation,
)
from .fetch import (
    VERIFY_TTL_SECONDS,
    Fetcher,
    record_age_seconds,
    verify_record_expired,
)
from .store import (
    load_index,
    rewrite_index,
    sanitize_code,
    save_sample,
    update_boxes,
    update_label,
)


from .proposal_detectors import (
    list_proposal_yolo_models,
    load_proposal_yolo_model,
    resolve_proposal_yolo,
)
from .routes.models import register_model_routes
from .routes.train import register_train_routes

@dataclass
class LabelerContext:
    """单个服务商的收件箱、样本库和网关抓取器。"""

    provider: str
    mode: str
    inbox: Path
    sample_root: Path
    fetcher: Fetcher | None = None
    prefetch: int = 4
    paused: bool = False


def stats(
    samples_root: Path, provider: str, inbox: Path, fetcher, prefetch: int
) -> dict:
    entries = load_index(samples_root, provider)
    default_kind = "text" if provider == "vone" else "click"

    def kind_of(entry: dict) -> str:
        return entry.get("kind") or default_kind

    click = sum(1 for e in entries if kind_of(e) == "click")
    text = sum(1 for e in entries if kind_of(e) == "text")
    accepted = 0
    edited = 0
    point_accepted = [0, 0, 0]
    point_total = [0, 0, 0]
    for entry in entries:
        if kind_of(entry) != "click":
            continue
        outcome, outcomes = evaluate_saved_click_suggestion(entry)
        if outcome == "accepted":
            accepted += 1
        elif outcome == "edited":
            edited += 1
        if not (
            isinstance(outcomes, list)
            and len(outcomes) >= 3
            and all(item in ("accepted", "edited") for item in outcomes[:3])
        ):
            continue
        for index in range(3):
            point_total[index] += 1
            if outcomes[index] == "accepted":
                point_accepted[index] += 1
    assisted = accepted + edited
    state = load_fetch_state(inbox)
    calibration = load_calibration()
    return {
        "queue": len(inbox_images(inbox)),
        "labeled_click": click,
        "labeled_text": text,
        "model_accuracy": {
            "accepted": accepted,
            "edited": edited,
            "assisted": assisted,
            "manual": max(0, click - assisted),
            "rate": round(accepted / assisted, 4) if assisted else None,
            "points": [
                {
                    "order": index + 1,
                    "accepted": point_accepted[index],
                    "total": point_total[index],
                    "rate": (
                        round(point_accepted[index] / point_total[index], 4)
                        if point_total[index]
                        else None
                    ),
                }
                for index in range(3)
            ],
        },
        "fetch": {
            "date": state.get("date", ""),
            "count": int(state.get("count", 0)),
            "max": fetcher.max_per_day if fetcher else 0,
        },
        "interval": fetcher.interval if fetcher else 0,
        "prefetch": prefetch,
        "calibration": calibration,
    }


def create_app(
    *,
    inbox: Path,
    sample_root: Path,
    provider: str,
    mode: str,
    webui: Path,
    fetcher: Fetcher | None = None,
    prefetch: int = 4,
):
    """向后兼容的单服务商应用工厂（供测试使用）。"""
    return create_site(
        [
            LabelerContext(
                provider=provider,
                mode=mode,
                inbox=inbox,
                sample_root=sample_root,
                fetcher=fetcher,
                prefetch=prefetch,
            )
        ],
        webui,
    )


def create_site(contexts: list[LabelerContext], webui: Path):
    """在同一个应用中服务多个服务商；通过 ``?provider=`` 选择。"""
    if not contexts:
        raise ValueError("at least one provider context is required")
    by_name: dict[str, LabelerContext] = {}
    for context in contexts:
        if context.provider in by_name:
            raise ValueError(f"duplicate provider {context.provider}")
        # 恢复上次关闭/重启前持久化的“停止获取”状态。
        context.paused = context.paused or load_paused(context.inbox)
        by_name[context.provider] = context
    default_context = contexts[0]

    app = Flask(__name__)
    app.json.ensure_ascii = False
    app.logger.setLevel(logging.INFO)
    work_lock = threading.Lock()
    prediction_lock = threading.Lock()
    predictions: dict[tuple, dict] = {}
    inbox_suggestions: dict[tuple, dict | None] = {}
    history_cache: dict[tuple[str, str, str], dict] = {}
    history_model_key: list[object] = [None]
    history_lock = threading.Lock()
    gallery_jobs_lock = threading.Lock()
    gallery_refreshing: set[str] = set()
    gallery_errors: dict[str, str] = {}
    webui_root = webui.resolve()

    def text_model_key():
        path = Path(__file__).resolve().parents[1] / "models" / "vone.pth"
        try:
            stat = path.stat()
            return (stat.st_mtime, stat.st_size)
        except OSError:
            return None

    def model_tag() -> str:
        key = text_model_key()
        return f"{key[0]}:{key[1]}" if key else ""

    def fail(status: int, message: str, code: str | None = None):
        payload = {"error": message}
        if code:
            payload["code"] = code
        response = jsonify(payload)
        response.status_code = status
        return response

    def audit(event: str, **fields) -> None:
        """写入可检索的结构化标注事件日志，包含模型建议与人工最终结果的差异。"""
        payload = {"event": event, **fields}
        app.logger.info(
            "labeler_audit %s",
            json.dumps(payload, ensure_ascii=False, sort_keys=True),
        )

    def point_distances(
        points: list, suggestion_points: list
    ) -> list[float | None]:
        distances: list[float | None] = []
        for index in range(3):
            try:
                point = points[index]
                suggested = suggestion_points[index]
                distances.append(
                    round(
                        math.hypot(
                            float(point[0]) - float(suggested[0]),
                            float(point[1]) - float(suggested[1]),
                        ),
                        1,
                    )
                )
            except (IndexError, TypeError, ValueError):
                distances.append(None)
        return distances

    register_train_routes(app, fail)
    register_model_routes(app, fail)

    def current_context(payload: dict | None = None) -> LabelerContext:
        name = request.args.get("provider", "")
        if not name and payload:
            name = str(payload.get("provider", ""))
        return by_name.get(name) or default_context

    def describe(context: LabelerContext) -> dict:
        return {
            "provider": context.provider,
            "mode": context.mode,
            "pattern": "click" if context.mode == "click" else "text",
            "remaining": len(inbox_images(context.inbox)),
            "verify": bool(
                context.fetcher is not None and hasattr(context.fetcher, "verify_code")
            ),
            "paused": context.paused,
        }

    def cooldown(context: LabelerContext) -> int:
        if context.fetcher is None:
            return 0
        return max(0, math.ceil(context.fetcher.retry_after()))

    def verification_state(context: LabelerContext, path: Path):
        fetcher = context.fetcher
        record = fetch_records(context.inbox).get(path.name, {})
        has_binding = bool(
            record.get("cgid") or getattr(fetcher, "last_image", "") == path.name
        )
        verify_expired = bool(
            fetcher is not None
            and hasattr(fetcher, "verify_code")
            and has_binding
            and verify_record_expired(record, path)
        )
        verifiable = bool(
            fetcher is not None
            and hasattr(fetcher, "verify_code")
            and has_binding
            and not verify_expired
        )
        return record, verifiable, verify_expired

    def text_suggestion(context: LabelerContext, path: Path):
        if context.mode == "click":
            return None
        try:
            stat = path.stat()
            cache_key = (
                context.provider,
                path.name,
                stat.st_mtime_ns,
                stat.st_size,
            )
        except OSError:
            cache_key = None
        if cache_key is not None:
            cached = inbox_suggestions.get(cache_key, "__miss__")
            if cached != "__miss__":
                return cached
        suggestion = None
        try:
            predicted = predict_text_sample(path, "")
        except (OSError, ImportError, ValueError):
            predicted = None
        except Exception:  # noqa: BLE001 - model is optional
            predicted = None
        if predicted and predicted.get("text"):
            suggestion = {
                "text": predicted["text"],
                "confidence": predicted.get("confidence"),
                "margin": predicted.get("margin"),
            }
        if cache_key is not None:
            if len(inbox_suggestions) > 500:
                inbox_suggestions.clear()
            inbox_suggestions[cache_key] = suggestion
        return suggestion

    def ensure_queue(context: LabelerContext):
        inbox = context.inbox
        fetcher = context.fetcher
        images = inbox_images(inbox)
        retry_after = 0.0
        fetch_error = ""
        if len(images) < context.prefetch and fetcher is not None and not context.paused:
            retry_after = fetcher.retry_after()
            if retry_after <= 0 and fetcher.daily_allowed():
                try:
                    fetcher.fetch()
                except Exception as exc:  # noqa: BLE001 - gateway/network
                    app.logger.warning("fetch failed: %s", exc)
                    fetch_error = str(exc)
                    retry_after = max(60, math.ceil(fetcher.retry_after()))
            images = inbox_images(inbox)
        return images, retry_after, fetch_error

    def label_action(kind: str, payload: dict):
        context = current_context(payload)
        inbox = context.inbox
        name = str(payload.get("name", ""))
        if not name or "/" in name or "\\" in name or name.startswith("."):
            return fail(400, "invalid file name", "invalid_file_name")
        image_path = inbox / name
        if not image_path.is_file():
            return fail(404, "image not found (already labeled?)", "image_not_found")
        gateway = gateway_index(inbox).get(name, "")
        verified = False
        try:
            if kind == "skip":
                skipped = inbox / "skipped"
                skipped.mkdir(exist_ok=True)
                shutil.move(str(image_path), str(skipped / name))
                return jsonify({"remaining": len(inbox_images(inbox))})
            if kind == "save":
                points = payload.get("points") or []
                if not isinstance(points, list) or not 1 <= len(points) <= 10:
                    return fail(400, "expected 1..10 points", "invalid_points")
                with Image.open(image_path) as opened:
                    image_width, image_height = opened.size
                prompt_chars = normalize_prompt_chars(payload.get("prompt_chars") or [])
                boxes = dedupe_glyph_boxes(
                    normalize_boxes(
                        payload.get("boxes") or [], image_width, image_height
                    ),
                    points=points,
                )
                extra: dict = {}
                proposal_photo_start: int | None = None
                if boxes:
                    # 快速保存可能在界面的目标框提议完成之前到达，或者缺少提示框：
                    # 只补全缺失的提示框/目标框；保留用户编辑以及
                    # 用户有意删除的干扰框。
                    have_targets = {
                        int(b["target_order"])
                        for b in boxes
                        if b.get("target_order") is not None
                    }
                    have_prompts = {
                        int(b.get("order") or 0)
                        for b in boxes
                        if b.get("role") == "prompt"
                    }
                    if len(have_targets) < len(points) or len(have_prompts) < len(
                        points
                    ):
                        try:
                            proposal = propose_boxes(image_path, points)
                            if proposal.get("photo_start"):
                                proposal_photo_start = int(proposal["photo_start"])
                            for item in boxes_from_proposal(proposal):
                                if (
                                    item["role"] == "prompt"
                                    and item.get("order") not in have_prompts
                                ) or (
                                    item.get("target_order") is not None
                                    and item["target_order"] not in have_targets
                                ):
                                    boxes.append(item)
                            boxes = dedupe_glyph_boxes(
                                normalize_boxes(boxes, image_width, image_height)
                            )
                        except Exception:  # noqa: BLE001 - 可选
                            pass
                    extra["boxes"] = boxes
                    extra["boxes_source"] = str(payload.get("boxes_source") or "review")
                    try:
                        parsed_photo_start = int(payload.get("photo_start") or 0)
                    except (TypeError, ValueError):
                        parsed_photo_start = 0
                    if parsed_photo_start > 0:
                        extra["photo_start"] = parsed_photo_start
                    elif proposal_photo_start:
                        extra["photo_start"] = proposal_photo_start
                else:
                    try:
                        proposal = propose_boxes(image_path, points)
                        boxes = dedupe_glyph_boxes(
                            normalize_boxes(
                                boxes_from_proposal(proposal),
                                image_width,
                                image_height,
                            )
                        )
                        if boxes:
                            extra["boxes"] = boxes
                            extra["boxes_source"] = "auto"
                            extra["photo_start"] = int(proposal.get("photo_start") or 0)
                    except Exception:  # noqa: BLE001 - 框提议为可选
                        pass
                if prompt_chars:
                    extra["prompt_chars"] = prompt_chars
                suggestion = normalize_click_suggestion(
                    payload.get("suggestion"), points
                )
                if suggestion is not None:
                    extra["suggestion_model"] = suggestion["model"]
                    extra["suggestion_confidence"] = suggestion["confidence"]
                    extra["suggestion_points"] = suggestion["points"]
                    extra["suggestion_boxes"] = suggestion["boxes"]
                    extra["suggestion_outcome"] = suggestion["outcome"]
                    if suggestion.get("point_confidences"):
                        extra["suggestion_point_confidences"] = suggestion[
                            "point_confidences"
                        ]
                    if suggestion.get("point_margins"):
                        extra["suggestion_point_margins"] = suggestion[
                            "point_margins"
                        ]
                    if suggestion.get("point_outcomes"):
                        extra["suggestion_point_outcomes"] = suggestion[
                            "point_outcomes"
                        ]
                saved = save_sample(
                    sample_root=context.sample_root,
                    provider=context.provider,
                    image_path=image_path,
                    gateway=gateway,
                    kind="click",
                    points=points,
                    mode="click",
                    extra=extra,
                )
                if saved is not None:
                    suggestion_points = (
                        (suggestion or {}).get("points") or []
                    )
                    audit(
                        "click_saved",
                        provider=context.provider,
                        sample=saved.name,
                        model=(suggestion or {}).get("model"),
                        confidence=(suggestion or {}).get("confidence"),
                        suggestion_points=suggestion_points,
                        points=points,
                        moved_px=point_distances(points, suggestion_points),
                        outcome=(suggestion or {}).get("outcome"),
                        point_outcomes=(suggestion or {}).get("point_outcomes"),
                        boxes_source=extra.get("boxes_source"),
                        boxes=len(extra.get("boxes") or []),
                    )
            else:
                code = str(payload.get("code", ""))
                if payload.get("verify"):
                    fetcher = context.fetcher
                    if fetcher is None or not hasattr(fetcher, "verify_code"):
                        return fail(400, "live verification is not enabled", "verification_unavailable")
                    record = fetch_records(inbox).get(name, {})
                    cgid = record.get("cgid") or ""
                    if not cgid and getattr(fetcher, "last_image", "") != name:
                        return fail(
                            409,
                            "this image predates verification support; fetch it again",
                            "verification_no_cgid",
                        )
                    if verify_record_expired(record, image_path):
                        return fail(
                            409,
                            "captcha verification expired (image fetched too long ago); "
                            "save without verification or fetch a new image",
                            "verification_expired",
                        )
                    result = fetcher.verify_code(code, cgid or None)
                    if not result["accepted"]:
                        return fail(
                            400,
                            "gateway rejected the captcha: "
                            + (result["message"] or f"Ret={result['ret']}"),
                            "captcha_rejected",
                        )
                    verified = True
                extra: dict = {}
                try:
                    predicted = predict_text_sample(image_path, code)
                    if predicted.get("text"):
                        extra = {
                            "suggestion": predicted["text"],
                            "suggestion_exact": bool(predicted.get("exact")),
                            "suggestion_distance": int(predicted.get("distance") or 0),
                            "suggestion_confidence": predicted.get("confidence"),
                            "suggestion_margin": predicted.get("margin"),
                            "suggestion_model": model_tag(),
                            "assisted": bool(payload.get("used_suggestion")),
                        }
                except Exception:  # noqa: BLE001 - 模型为可选
                    extra = {}
                saved = save_sample(
                    sample_root=context.sample_root,
                    provider=context.provider,
                    image_path=image_path,
                    gateway=gateway,
                    kind="text",
                    code=code,
                    mode="text",
                    verified=verified,
                    extra=extra,
                )
        except Exception as exc:  # noqa: BLE001 - 存储边界
            return fail(500, str(exc))
        return jsonify(
            {
                "saved": str(saved) if saved else "duplicate",
                "verified": verified,
                "remaining": len(inbox_images(inbox)),
            }
        )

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
        return jsonify({"ok": True, "remaining": len(inbox_images(context.inbox))})

    @app.get("/api/state")
    def api_state():
        context = current_context()
        data = describe(context)
        data["cooldown"] = cooldown(context)
        data["providers"] = [describe(item) for item in contexts]
        return jsonify(data)

    @app.get("/api/stats")
    def api_stats():
        context = current_context()
        payload = stats(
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

    @app.post("/api/fetch")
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

    def prediction_cache_path(context: LabelerContext) -> Path:
        return context.inbox / ".text-prediction-cache.json"

    def maybe_load_prediction_cache(context: LabelerContext, tag: str) -> None:
        if not tag:
            return
        path = prediction_cache_path(context)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if payload.get("model_tag") != tag or payload.get("provider") != context.provider:
            return
        with history_lock:
            for item in payload.get("entries") or []:
                sha = str(item.get("sha256") or "")
                label = str(item.get("label") or "")
                prediction = item.get("prediction")
                if sha and label and isinstance(prediction, dict):
                    history_cache[(context.provider, sha, label)] = prediction

    def save_prediction_cache_locked(context: LabelerContext, tag: str) -> None:
        if not tag:
            return
        entries = [
            {"sha256": sha, "label": label, "prediction": prediction}
            for (provider, sha, label), prediction in history_cache.items()
            if provider == context.provider
        ]
        path = prediction_cache_path(context)
        try:
            context.inbox.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(".text-prediction-cache.tmp")
            tmp.write_text(
                json.dumps(
                    {
                        "model_tag": tag,
                        "provider": context.provider,
                        "entries": entries,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            tmp.replace(path)
        except OSError:
            pass

    def start_gallery_refresh(
        context: LabelerContext,
        tag: str,
        missing: list[tuple[str, str, str]],
    ) -> None:
        provider = context.provider
        with gallery_jobs_lock:
            if provider in gallery_refreshing or not missing:
                return
            gallery_refreshing.add(provider)
            gallery_errors.pop(provider, None)

        def worker():
            try:
                for start in range(0, len(missing), 64):
                    chunk = missing[start : start + 64]
                    batch = predict_text_batch(
                        [(Path(image), label) for _sha, label, image in chunk]
                    )
                    with history_lock:
                        for (sha, label, _image), prediction in zip(chunk, batch):
                            if prediction is not None:
                                history_cache[(provider, sha, label)] = prediction
                        save_prediction_cache_locked(context, tag)
            except Exception as exc:  # noqa: BLE001 - 模型可选
                with gallery_jobs_lock:
                    gallery_errors[provider] = str(exc)
            finally:
                with gallery_jobs_lock:
                    gallery_refreshing.discard(provider)

        threading.Thread(target=worker, daemon=True).start()

    def collect_text_history(
        context: LabelerContext,
        limit: int | None,
        *,
        background_missing: bool = False,
    ) -> dict:
        entries = load_index(context.sample_root, context.provider)
        default_kind = "text" if context.provider == "vone" else "click"
        text = [
            entry
            for entry in entries
            if (entry.get("kind") or default_kind) == "text"
            and entry.get("label")
            and entry.get("_file")
        ]
        text.reverse()  # 最新的排在前面
        model_key = text_model_key()
        tag = model_tag()
        with history_lock:
            if history_model_key[0] != model_key:
                history_cache.clear()
                history_model_key[0] = model_key
        maybe_load_prediction_cache(context, tag)
        candidates = text[:limit] if limit is not None else text
        predictions_by_sha: dict[str, dict] = {}
        missing: list[tuple[str, str, str]] = []
        with history_lock:
            for entry in candidates:
                label = str(entry.get("label"))
                sha = str(entry.get("image_sha256"))
                if (
                    entry.get("suggestion") is not None
                    and entry.get("suggestion_model") == tag
                ):
                    predictions_by_sha[sha] = {
                        "text": entry.get("suggestion"),
                        "exact": bool(entry.get("suggestion_exact")),
                        "distance": int(entry.get("suggestion_distance") or 0),
                        "confidence": entry.get("suggestion_confidence"),
                        "margin": entry.get("suggestion_margin"),
                    }
                    continue
                key = (context.provider, sha, label)
                prediction = history_cache.get(key)
                if prediction is not None:
                    predictions_by_sha[sha] = prediction
                else:
                    missing.append((sha, label, str(entry.get("_file"))))
        if missing:
            if background_missing:
                start_gallery_refresh(context, tag, list(missing))
            else:
                try:
                    batch = predict_text_batch(
                        [(Path(image), label) for _sha, label, image in missing]
                    )
                except Exception:  # noqa: BLE001 - 模型可选
                    batch = [None] * len(missing)
                with history_lock:
                    for (sha, label, _image), prediction in zip(missing, batch):
                        if prediction is not None:
                            history_cache[(context.provider, sha, label)] = prediction
                            predictions_by_sha[sha] = prediction
                    if any(prediction is not None for prediction in batch):
                        save_prediction_cache_locked(context, tag)
        rows = []
        scored_rows = []
        for entry in candidates:
            label = str(entry.get("label"))
            sha = str(entry.get("image_sha256"))
            prediction = predictions_by_sha.get(sha)
            if prediction is None and not background_missing:
                continue
            row = {
                "sha256": sha,
                "label": label,
                "suggestion": prediction.get("text") if prediction else None,
                "exact": bool(prediction.get("exact")) if prediction else None,
                "distance": int(prediction.get("distance") or 0) if prediction else None,
                "confidence": prediction.get("confidence") if prediction else None,
                "margin": prediction.get("margin") if prediction else None,
                "captured_at": entry.get("captured_at"),
                "verified": bool(entry.get("verified")),
                "assisted": bool(entry.get("assisted")),
                "source": entry.get("source", ""),
            }
            rows.append(row)
            if prediction is not None:
                scored_rows.append(row)
        total = len(scored_rows)
        exact_count = sum(1 for row in scored_rows if row["exact"])
        char_total = sum(len(row["label"]) for row in scored_rows)
        char_ok = sum(
            max(0, len(row["label"]) - int(row["distance"] or 0))
            for row in scored_rows
        )
        unassisted = [row for row in scored_rows if not row["assisted"]]
        buckets = {
            "high": {"rows": 0, "exact": 0},
            "medium": {"rows": 0, "exact": 0},
            "low": {"rows": 0, "exact": 0},
        }
        for row in scored_rows:
            confidence = row["confidence"]
            bucket = (
                "high"
                if confidence is not None and confidence >= -0.45
                else "medium"
                if confidence is not None and confidence >= -0.7
                else "low"
            )
            buckets[bucket]["rows"] += 1
            buckets[bucket]["exact"] += int(bool(row["exact"]))
        for bucket in buckets.values():
            bucket["rate"] = (
                round(bucket["exact"] / bucket["rows"], 4) if bucket["rows"] else None
            )
        metrics = {
            "rows": total,
            "exact": round(exact_count / total, 4) if total else None,
            "char_accuracy": (round(char_ok / char_total, 4) if char_total else None),
            "mismatches": total - exact_count,
            "mean_distance": (
                round(
                    sum(int(row["distance"] or 0) for row in scored_rows) / total, 3
                )
                if total
                else None
            ),
            "unassisted_rows": len(unassisted),
            "unassisted_exact": (
                round(
                    sum(1 for row in unassisted if row["exact"]) / len(unassisted),
                    4,
                )
                if unassisted
                else None
            ),
            "buckets": buckets,
        }
        sources: dict[str, int] = {}
        for entry in text:
            source = str(entry.get("source") or "unknown")
            sources[source] = sources.get(source, 0) + 1
        verified = sum(1 for entry in text if entry.get("verified"))
        assisted = sum(1 for entry in text if entry.get("assisted"))
        return {
            "provider": context.provider,
            "total_text": len(text),
            "scored": total,
            "metrics": metrics,
            "entries": rows,
            "all_stats": {
                "total": len(text),
                "verified": verified,
                "unverified": len(text) - verified,
                "assisted": assisted,
                "manual": len(text) - assisted,
                "sources": sources,
            },
        }

    @app.get("/api/history")
    def api_history():
        context = current_context()
        try:
            limit = int(request.args.get("limit", 50))
        except (TypeError, ValueError):
            limit = 50
        limit = max(1, min(limit, 500))
        data = collect_text_history(context, limit)
        return jsonify(
            {
                "provider": data["provider"],
                "total_text": data["total_text"],
                "scored": data["scored"],
                "limit": limit,
                "metrics": data["metrics"],
                "entries": data["entries"],
            }
        )

    @app.get("/api/gallery/text")
    def api_gallery_text():
        context = current_context()
        data = collect_text_history(context, None, background_missing=True)
        with gallery_jobs_lock:
            error = gallery_errors.get(context.provider)
        stats = {
            **data["metrics"],
            **data["all_stats"],
            "scored": data["scored"],
            "pending": data["total_text"] - data["scored"],
            **({"error": error} if error else {}),
        }
        return jsonify(
            {
                "provider": data["provider"],
                "entries": data["entries"],
                "stats": stats,
            }
        )

    @app.get("/api/calibration")
    def api_calibration():
        return jsonify({"calibration": load_calibration()})

    @app.get("/api/labeled/list")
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

    @app.get("/api/labeled/image")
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
                            return Response(
                                encoded.tobytes(), mimetype="image/png"
                            )
                except Exception:  # noqa: BLE001 - 清理失败时回退原图
                    pass
        data = Path(entry["_file"]).read_bytes()
        content_type = "image/jpeg" if image_suffix(data) == "jpg" else "image/png"
        return Response(data, mimetype=content_type)

    @app.get("/api/inbox/image")
    def api_inbox_image():
        context = current_context()
        name = request.args.get("name", "")
        if not name or "/" in name or "\\" in name or name.startswith("."):
            return fail(400, "invalid file name", "invalid_file_name")
        path = context.inbox / name
        if not path.is_file():
            return fail(404, "image not found", "image_not_found")
        data = path.read_bytes()
        content_type = "image/jpeg" if image_suffix(data) == "jpg" else "image/png"
        return Response(data, mimetype=content_type)

    @app.get("/api/queue")
    def api_queue():
        context = current_context()
        images, retry_after, fetch_error = ensure_queue(context)
        items = []
        for path in images:
            try:
                with Image.open(path) as image:
                    width, height = image.size
            except Exception as exc:  # noqa: BLE001 - skip corrupt image
                app.logger.warning("queue image unreadable: %s: %s", path.name, exc)
                continue
            record, verifiable, verify_expired = verification_state(context, path)
            age = record_age_seconds(record, path)
            remaining = (
                max(0, math.ceil(VERIFY_TTL_SECONDS - age))
                if verifiable and age is not None
                else 0
            )
            items.append(
                {
                    "name": path.name,
                    "width": width,
                    "height": height,
                    "fetched_at": record.get("fetched_at", ""),
                    "age_seconds": None if age is None else int(age),
                    "verifiable": verifiable,
                    "verify_expired": verify_expired,
                    "verify_ttl_seconds": int(VERIFY_TTL_SECONDS),
                    "verify_remaining_seconds": int(remaining),
                    "suggestion": text_suggestion(context, path),
                }
            )
        return jsonify(
            {
                "provider": context.provider,
                "mode": context.mode,
                "items": items,
                "remaining": len(images),
                "retry_after": math.ceil(retry_after),
                "paused": context.paused,
                "error": fetch_error,
            }
        )

    @app.get("/api/next")
    def api_next():
        context = current_context()
        fetcher = context.fetcher
        images, retry_after, fetch_error = ensure_queue(context)
        requested_name = request.args.get("name", "")
        requested_path = None
        if (
            requested_name
            and "/" not in requested_name
            and "\\" not in requested_name
            and not requested_name.startswith(".")
        ):
            candidate = context.inbox / requested_name
            if candidate.is_file():
                requested_path = candidate
        if requested_path is not None:
            path = requested_path
            images = inbox_images(context.inbox)
        else:
            if not images:
                if fetch_error:
                    return jsonify(
                        {
                            "remaining": 0,
                            "retry_after": retry_after,
                            "error": fetch_error,
                        }
                    )
                if fetcher is not None and not fetcher.daily_allowed():
                    return jsonify({"remaining": 0, "daily_cap": True})
                return jsonify(
                    {
                        "remaining": 0,
                        "retry_after": math.ceil(retry_after),
                        "paused": context.paused,
                    }
                )
            path = images[0]
        try:
            with Image.open(path) as image:
                width, height = image.size
            data = path.read_bytes()
        except Exception as exc:  # noqa: BLE001 - 抓取数据损坏
            path.rename(path.with_suffix(path.suffix + ".bad"))
            return fail(500, f"cannot read {path.name}: {exc}")
        suffix = (
            "jpeg"
            if path.suffix.lower() in (".jpg", ".jpeg")
            else path.suffix.lstrip(".")
        )
        _record, verifiable, verify_expired = verification_state(context, path)
        suggestion = text_suggestion(context, path)
        return jsonify(
            {
                "name": path.name,
                "image_sha256": hashlib.sha256(data).hexdigest(),
                "suggestion": suggestion,
                "verifiable": verifiable,
                "verify_expired": verify_expired,
                "verify_ttl_seconds": int(VERIFY_TTL_SECONDS),
                "image": f"data:image/{suffix};base64,"
                + base64.b64encode(data).decode(),
                "width": width,
                "height": height,
                "remaining": len(images),
            }
        )

    @app.get("/api/propose/models")
    def api_propose_models():
        return jsonify({"models": list_proposal_yolo_models()})

    @app.post("/api/propose")
    def api_propose():
        payload = request.get_json(silent=True) or {}
        context = current_context(payload)
        if context.mode != "click":
            return fail(400, "box proposals are only available in click mode", "box_mode_only")
        name = str(payload.get("name", ""))
        if not name or "/" in name or "\\" in name or name.startswith("."):
            return fail(400, "invalid file name", "invalid_file_name")
        image_path = context.inbox / name
        if not image_path.is_file():
            return fail(404, "image not found", "image_not_found")
        detector_model = payload.get("model")
        if detector_model is not None:
            detector_model = str(detector_model).strip() or None
        if detector_model and resolve_proposal_yolo(detector_model) is None:
            return fail(400, "unknown detector model", "invalid_model")
        points = payload.get("points") or []
        try:
            return jsonify(
                propose_boxes(
                    image_path,
                    points,
                    detector_model=detector_model,
                )
            )
        except Exception as exc:  # noqa: BLE001 - cv2/模型边界
            return fail(503, str(exc))

    @app.post("/api/bg-clean")
    def api_bg_clean():
        payload = request.get_json(silent=True) or {}
        context = current_context(payload)
        if context.mode != "click":
            return fail(400, "background filtering is only available in click mode", "box_mode_only")
        name = str(payload.get("name", "")).strip()
        sha = str(payload.get("sha", "")).strip()
        image_path: Path | None = None
        if name:
            if "/" in name or "\\" in name or name.startswith("."):
                return fail(400, "invalid file name", "invalid_file_name")
            candidate = context.inbox / name
            if not candidate.is_file():
                return fail(404, "image not found", "image_not_found")
            image_path = candidate
        elif sha:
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
        else:
            return fail(400, "name or sha is required", "invalid_input")
        try:
            import base64

            import cv2

            model = backgrounds.load_default_background_model()
            if model is None:
                return jsonify({"matched": False, "image": None})
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                return fail(404, "cannot read image")
            rgba, template = backgrounds.transparent_image(image, model)
            if rgba is None or template is None:
                return jsonify({"matched": False, "image": None})
            ok, encoded = cv2.imencode(".png", rgba)
            if not ok:
                return fail(500, "could not encode filtered image")
            data_url = "data:image/png;base64," + base64.b64encode(
                encoded.tobytes()
            ).decode()
            return jsonify(
                {
                    "matched": True,
                    "image": data_url,
                    "template": template.index,
                }
            )
        except ImportError:
            return fail(503, "opencv is not installed", "solver_unavailable")
        except Exception as exc:  # noqa: BLE001 - 图像处理边界
            return fail(503, str(exc))

    @app.post("/api/detect")
    def api_detect():
        payload = request.get_json(silent=True) or {}
        context = current_context(payload)
        if context.mode != "click":
            return fail(400, "point detection is only available in click mode", "box_mode_only")
        name = str(payload.get("name", ""))
        if not name or "/" in name or "\\" in name or name.startswith("."):
            return fail(400, "invalid file name", "invalid_file_name")
        image_path = context.inbox / name
        if not image_path.is_file():
            return fail(404, "image not found", "image_not_found")
        detector_model = payload.get("model")
        if detector_model is not None:
            detector_model = str(detector_model).strip() or None
        if detector_model and resolve_proposal_yolo(detector_model) is None:
            return fail(400, "unknown detector model", "invalid_model")
        model = load_proposal_yolo_model(detector_model)
        if model is None:
            return fail(
                503,
                "YOLO detector is not available",
                "detector_unavailable",
            )
        from clickcaptcha.pipeline import solve_image as solve_click_image

        try:
            result = solve_click_image(image_path, model)
            points = result.get("coordinates") or []
            proposal = propose_boxes(
                image_path,
                points,
                detector_model=detector_model,
            )
        except Exception as exc:  # noqa: BLE001 - cv2/模型边界
            return fail(503, str(exc), "detect_failed")
        return jsonify(
            {
                "points": points,
                "confidence": result.get("confidence", 0.0),
                "point_confidences": result.get("point_confidences") or [],
                "point_row_margins": result.get("point_row_margins") or [],
                "point_assignment_margins": result.get(
                    "point_assignment_margins"
                )
                or [],
                "conflicts": result.get("conflicts") or [],
                "top_candidates": result.get("top_candidates") or [],
                "assignments": result.get("assignments") or [],
                "detector_model": proposal.get("detector_model"),
                "proposal": proposal,
            }
        )

    @app.post("/api/save")
    def api_save():
        return label_action("save", request.get_json(silent=True) or {})

    @app.post("/api/text")
    def api_text():
        return label_action("text", request.get_json(silent=True) or {})

    @app.post("/api/skip")
    def api_skip():
        return label_action("skip", request.get_json(silent=True) or {})

    @app.post("/api/labeled/delete")
    def api_delete():
        payload = request.get_json(silent=True) or {}
        predictions.clear()
        return review_action("delete", payload)

    @app.post("/api/labeled/relabel")
    def api_relabel():
        payload = request.get_json(silent=True) or {}
        predictions.clear()
        return review_action("relabel", payload)

    @app.post("/api/labeled/detect-boxes")
    def api_labeled_detect_boxes():
        payload = request.get_json(silent=True) or {}
        context = current_context(payload)
        if context.mode != "click":
            return fail(400, "box detection is only available in click mode", "box_mode_only")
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
            audit(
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

    @app.post("/api/labeled/boxes")
    def api_labeled_boxes():
        payload = request.get_json(silent=True) or {}
        context = current_context(payload)
        if context.mode != "click":
            return fail(400, "box editing is only available in click mode", "box_mode_only")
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
        audit(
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

    @app.post("/api/labeled/correct")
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
        predictions.clear()
        return jsonify({"ok": True, "label": label})

    def click_model_tag() -> tuple:
        from ..backgrounds import default_background_model_path
        from ..pipeline import default_embedder_path, default_model_path

        parts = []
        for path in (
            default_model_path(),
            default_embedder_path(),
            default_background_model_path(),
        ):
            try:
                stat = path.stat()
                parts.append((str(path), stat.st_mtime_ns, stat.st_size))
            except OSError:
                parts.append((str(path), None, None))
        return tuple(parts)

    @app.post("/api/labeled/predict")
    def api_predict():
        payload = request.get_json(silent=True) or {}
        context = current_context(payload)
        sha = str(payload.get("sha", ""))
        if not sha:
            return fail(400, "sha is required", "invalid_input")
        key = (context.provider, sha, click_model_tag())
        with prediction_lock:
            if key in predictions:
                return jsonify(predictions[key])
            entries = load_index(context.sample_root, context.provider)
            entry = next(
                (e for e in entries if str(e.get("image_sha256")) == sha), None
            )
            if not entry or not entry.get("_file"):
                return fail(404, "sample not found", "sample_not_found")
            kind = entry.get("kind") or (
                "text" if context.provider == "vone" else "click"
            )
            try:
                if kind == "text":
                    prediction = predict_text_sample(
                        Path(entry["_file"]), str(entry.get("label", ""))
                    )
                else:
                    prediction = predict_sample(
                        Path(entry["_file"]), entry.get("points") or []
                    )
            except ImportError:
                return fail(503, "solver extra not installed (uv sync --extra click)", "solver_unavailable")
            except FileNotFoundError as exc:
                return fail(503, str(exc))
            except Exception as exc:  # noqa: BLE001 - 求解器边界
                return fail(500, str(exc))
            predictions[key] = prediction
            return jsonify(prediction)

    @app.post("/api/eval")
    def api_eval():
        context = current_context()
        if not work_lock.acquire(blocking=False):
            return fail(409, "another evaluation/calibration is running", "work_busy")
        try:
            return jsonify(
                {"output": run_evaluation(context.sample_root, context.provider)}
            )
        except Exception as exc:  # noqa: BLE001 - 命令行边界
            return fail(500, str(exc))
        finally:
            work_lock.release()

    @app.post("/api/eval-pipeline")
    def api_eval_pipeline():
        payload = request.get_json(silent=True) or {}
        context = current_context(payload)
        split = str(payload.get("split", "val"))
        if split not in ("train", "val", "all"):
            return fail(400, "split must be train, val or all")
        if not work_lock.acquire(blocking=False):
            return fail(409, "another evaluation/calibration is running", "work_busy")
        try:
            return jsonify(
                {
                    "output": run_pipeline_evaluation(
                        context.sample_root, context.provider, split=split
                    )
                }
            )
        except Exception as exc:  # noqa: BLE001 - 模型/命令行边界
            return fail(500, str(exc))
        finally:
            work_lock.release()

    @app.post("/api/calibrate")
    def api_calibrate():
        context = current_context()
        if not work_lock.acquire(blocking=False):
            return fail(409, "another evaluation/calibration is running", "work_busy")
        try:
            return jsonify(calibrate(context.sample_root, context.provider))
        except Exception as exc:  # noqa: BLE001 - 命令行边界
            return fail(500, str(exc))
        finally:
            work_lock.release()

    @app.get("/")
    def index():
        return send_from_directory(webui, "index.html")

    @app.get("/<path:asset>")
    def spa(asset: str):
        if asset.startswith("api/"):
            return fail(404, "not found")
        candidate = (webui / asset).resolve()
        try:
            candidate.relative_to(webui_root)
        except ValueError:
            return fail(403, "forbidden")
        if candidate.is_file():
            return send_from_directory(webui, asset)
        return send_from_directory(webui, "index.html")

    return app
