"""aTrust 点击标注的自动框提议、校验、回填和导出。

现有的点击标签只保存三个目标*点*。YOLO 和匹配模型还需要框：

- 提示（源）字形框：来自 ``caption_templates``；
- 目标（被点击的场景字形）框：由点击点 + 模板匹配的缩放/角度得到；
- 干扰项（场景字形）候选框：来自热力图检测器。

``propose_boxes`` 为单张图像生成这些框；``normalize_boxes`` 校验标注器发送的
数据；``backfill_boxes`` 为旧样本回填框；``export_boxes`` 写出 YOLO 标签以及
源/目标裁剪图。
"""

from __future__ import annotations

import json
import logging
import os
import statistics
from pathlib import Path

from .geometry import (
    _assign_yolo_boxes,
    _clamp_box,
    _iou,
    _is_duplicate_box,
    _nearest_yolo_box,  # noqa: F401
    _point_box_cost,  # noqa: F401
    _point_box_distance,  # noqa: F401
    _rotated_aabb,
    dedupe_glyph_boxes,
)
from .proposal_detectors import (
    _detect_yolo_boxes,
    _load_proposal_detector,
    _load_proposal_yolo,
    resolve_proposal_yolo,
)
from .store import provider_dir, resolve_sample_image
from .box_suggestions import (
    CLICK_SUGGESTION_PADDING,
    CLICK_SUGGESTION_RADIUS,
    click_suggestion_outcome,
    click_suggestion_point_outcomes,
    evaluate_saved_click_suggestion,
    normalize_click_suggestion,
)

BOX_ROLES = ("prompt", "glyph")

__all__ = [
    "BOX_ROLES",
    "CLICK_SUGGESTION_PADDING",
    "CLICK_SUGGESTION_RADIUS",
    "backfill_boxes",
    "boxes_from_proposal",
    "clean_stored_boxes",
    "click_suggestion_outcome",
    "click_suggestion_point_outcomes",
    "evaluate_saved_click_suggestion",
    "export_boxes",
    "normalize_boxes",
    "normalize_click_suggestion",
    "normalize_prompt_chars",
    "propose_boxes",
    "repair_auto_boxes",
]

logger = logging.getLogger(__name__)


def normalize_boxes(boxes, width: int, height: int) -> list[dict]:
    """校验界面/回填的框标注；返回清理后的列表。"""
    result: list[dict] = []
    seen: set[tuple] = set()
    for item in (boxes or [])[:64]:
        if not isinstance(item, dict):
            continue
        raw = item.get("box")
        if not (isinstance(raw, (list, tuple)) and len(raw) == 4):
            continue
        try:
            box = _clamp_box(raw, width, height)
        except (TypeError, ValueError):
            continue
        role = item.get("role") if item.get("role") in BOX_ROLES else "glyph"
        record: dict = {"role": role, "box": box}
        if item.get("reviewed"):
            record["reviewed"] = True
        if role == "prompt":
            try:
                order = int(item.get("order") or 0)
            except (TypeError, ValueError):
                order = 0
            if order > 0:
                record["order"] = order
        else:
            order = item.get("target_order")
            if order is not None:
                try:
                    record["target_order"] = int(order)
                except (TypeError, ValueError):
                    pass
            angle = item.get("angle")
            if angle is not None:
                try:
                    record["angle"] = round(float(angle), 1)
                except (TypeError, ValueError):
                    pass
        char = str(item.get("char") or "").strip()
        if char:
            record["char"] = char[:8]
        source = str(item.get("source") or "").strip()
        if source:
            record["source"] = source[:16]
        key = (
            role,
            tuple(box),
            record.get("order"),
            record.get("target_order"),
        )
        if key in seen:
            continue
        seen.add(key)
        result.append(record)
    return result


def normalize_prompt_chars(value) -> list[str]:
    if isinstance(value, str):
        chars = list("".join(value.split()))
    elif isinstance(value, (list, tuple)):
        chars = [str(c).strip() for c in value if str(c).strip()]
    else:
        chars = []
    return [c[:8] for c in chars if c][:8]


def boxes_from_proposal(proposal: dict) -> list[dict]:
    boxes: list[dict] = []
    for box in proposal.get("prompt_boxes", []):
        boxes.append(
            {
                "role": "prompt",
                "order": box.get("order"),
                "box": box["box"],
                "source": "caption",
            }
        )
    for box in proposal.get("target_boxes", []):
        boxes.append(
            {
                "role": "glyph",
                "target_order": box.get("order"),
                "box": box["box"],
                "angle": box.get("angle", 0),
                "source": box.get("source", "match"),
            }
        )
    for box in proposal.get("glyph_boxes", []):
        boxes.append(
            {
                "role": "glyph",
                "box": box["box"],
                "source": box.get("source", "detector"),
            }
        )
    return boxes


def propose_boxes(
    image_path: Path | str,
    points: list[list[int]] | None = None,
    include_distractors: bool = True,
    detector_model: str | None = None,
) -> dict:
    """为单张点击图像提议提示框/目标框/干扰框。"""
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("opencv not installed (uv sync --extra click)") from exc
    from ..solver import _match_template, caption_start, caption_templates

    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("could not decode image")
    try:
        from .. import backgrounds

        bg_model = backgrounds.load_default_background_model()
        if bg_model is not None:
            image, _ = backgrounds.clean_image(image, bg_model)
    except Exception:  # noqa: BLE001 - 背景模板为可选增强
        pass
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    clean_points = []
    for point in points or []:
        if isinstance(point, (list, tuple)) and len(point) >= 2:
            clean_points.append([int(point[0]), int(point[1])])
    clean_points = clean_points[:3]

    start = caption_start(gray)
    resolved_model = resolve_proposal_yolo(detector_model)
    proposal: dict = {
        "prompt_boxes": [],
        "target_boxes": [],
        "glyph_boxes": [],
        "photo_start": int(start) if start > 0 else 0,
        "detector_model": resolved_model.name if resolved_model else None,
    }
    if start <= 0 or start >= height:
        return proposal

    caption, glyph_boxes = caption_templates(gray, start)
    scene = cv2.GaussianBlur(gray[:start].astype(np.float32), (3, 3), 0)
    yolo_boxes: list[tuple[float, float, float, float, float]] = []
    try:
        yolo_model = _load_proposal_yolo(detector_model)
        if yolo_model is not None:
            yolo_boxes = _detect_yolo_boxes(yolo_model, image[:start])
    except Exception as exc:  # noqa: BLE001 - 框提议为尽力而为
        logger.debug("YOLO proposals failed: %s", exc)
    yolo_assignment = _assign_yolo_boxes(clean_points, yolo_boxes)
    used_yolo: set[int] = {
        index for index in yolo_assignment if index is not None
    }
    target_sizes: list[tuple[float, float]] = []
    for order, box in enumerate(glyph_boxes, 1):
        prompt_box = _clamp_box(
            [box[0], box[1] + start, box[2], box[3] + start], width, height
        )
        proposal["prompt_boxes"].append({"order": order, "box": prompt_box})
        if order > len(clean_points):
            continue
        cx, cy = clean_points[order - 1]
        template = caption[box[1] : box[3] + 1, box[0] : box[2] + 1]
        score, _mx, _my, scale, angle = _match_template(scene, template)
        if score < 0.15:
            scale = 0.0
            angle = 0
        yolo_index = (
            yolo_assignment[order - 1]
            if order - 1 < len(yolo_assignment)
            else None
        )
        if yolo_index is not None:
            y1, y2 = yolo_boxes[yolo_index][1], yolo_boxes[yolo_index][3]
            x1, x2 = yolo_boxes[yolo_index][0], yolo_boxes[yolo_index][2]
            target_box = _clamp_box([x1, y1, x2, y2], width, height)
            yolo_conf = yolo_boxes[yolo_index][4]
            proposal["target_boxes"].append(
                {
                    "order": order,
                    "box": target_box,
                    "angle": angle,
                    "score": round(float(yolo_conf), 3),
                    "source": "yolo",
                }
            )
            target_sizes.append((x2 - x1 + 1, y2 - y1 + 1))
            continue
        tw = (box[2] - box[0] + 1) * (scale if scale > 0 else 1.0)
        th = (box[3] - box[1] + 1) * (scale if scale > 0 else 1.0)
        aabb = _rotated_aabb(cx, cy, tw, th, angle)
        proposal["target_boxes"].append(
            {
                "order": order,
                "box": _clamp_box(aabb, width, height),
                "angle": angle,
                "score": round(float(score), 3),
                "source": "match",
            }
        )
        target_sizes.append((tw, th))

    if include_distractors and yolo_boxes:
        target_boxes = [b["box"] for b in proposal["target_boxes"]]
        for index, (x1, y1, x2, y2, conf) in enumerate(yolo_boxes):
            if index in used_yolo:
                continue
            box = _clamp_box([x1, y1, x2, y2], width, height)
            if any(_iou(box, target) > 0.25 for target in target_boxes):
                continue
            if any(
                _iou(box, existing["box"]) > 0.6 for existing in proposal["glyph_boxes"]
            ):
                continue
            proposal["glyph_boxes"].append(
                {
                    "box": box,
                    "score": round(float(conf), 3),
                    "source": "yolo",
                }
            )
    elif include_distractors:
        try:
            model = _load_proposal_detector()
            if model is not None:
                from ..detect import detect_glyphs

                centers = detect_glyphs(
                    model, gray, threshold=0.25, min_distance=14, max_peaks=14
                )
                if target_sizes:
                    glyph_w = statistics.median(s[0] for s in target_sizes)
                    glyph_h = statistics.median(s[1] for s in target_sizes)
                else:
                    prompt_w = [
                        b["box"][2] - b["box"][0] + 1 for b in proposal["prompt_boxes"]
                    ]
                    prompt_h = [
                        b["box"][3] - b["box"][1] + 1 for b in proposal["prompt_boxes"]
                    ]
                    glyph_w = (statistics.median(prompt_w) * 1.5) if prompt_w else 30
                    glyph_h = (statistics.median(prompt_h) * 1.5) if prompt_h else 30
                glyph_w = max(18.0, min(64.0, glyph_w))
                glyph_h = max(18.0, min(64.0, glyph_h))
                target_boxes = [b["box"] for b in proposal["target_boxes"]]
                for x, y, score in centers:
                    if y >= start:
                        continue
                    if any(
                        (x - px) ** 2 + (y - py) ** 2 < 20**2 for px, py in clean_points
                    ):
                        continue
                    box = _clamp_box(
                        [
                            x - glyph_w / 2,
                            y - glyph_h / 2,
                            x + glyph_w / 2,
                            y + glyph_h / 2,
                        ],
                        width,
                        height,
                    )
                    if any(_iou(box, target) > 0.25 for target in target_boxes):
                        continue
                    proposal["glyph_boxes"].append(
                        {
                            "box": box,
                            "score": round(float(score), 3),
                            "source": "detector",
                        }
                    )
        except Exception as exc:  # noqa: BLE001 - 框提议为尽力而为
            logger.debug("distractor proposals failed: %s", exc)
    if proposal["glyph_boxes"] or proposal["target_boxes"]:
        records: list[dict] = []
        for target in proposal["target_boxes"]:
            records.append(
                {
                    "role": "glyph",
                    "target_order": target.get("order"),
                    "box": target["box"],
                    "angle": target.get("angle"),
                    "source": target.get("source", "match"),
                    "score": target.get("score"),
                }
            )
        for glyph in proposal["glyph_boxes"]:
            records.append(
                {
                    "role": "glyph",
                    "box": glyph["box"],
                    "source": glyph.get("source", "detector"),
                    "score": glyph.get("score"),
                }
            )
        cleaned = dedupe_glyph_boxes(records, points=clean_points)
        proposal["target_boxes"] = [
            {
                "order": item["target_order"],
                "box": item["box"],
                "angle": item.get("angle", 0.0) or 0.0,
                "score": item.get("score"),
                "source": item.get("source", "match"),
            }
            for item in cleaned
            if item.get("target_order") is not None
        ]
        proposal["target_boxes"].sort(key=lambda item: item["order"])
        proposal["glyph_boxes"] = [
            {
                "box": item["box"],
                "source": item.get("source", "detector"),
                "score": item.get("score"),
            }
            for item in cleaned
            if item.get("target_order") is None
        ]
    return proposal


def backfill_boxes(
    sample_root: Path,
    provider: str = "atrust",
    *,
    include_distractors: bool = True,
    force: bool = False,
    skip_reviewed: bool = False,
    limit: int | None = None,
    verbose: bool = True,
) -> dict:
    """为已有的点击样本添加自动框（保留点和标签）。"""
    directory = provider_dir(sample_root, provider)
    index_path = directory / "index.jsonl"
    try:
        lines = index_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return {"total": 0, "updated": 0, "skipped": 0, "failed": 0}
    counts = {"total": 0, "updated": 0, "skipped": 0, "failed": 0}
    out_lines: list[str] = []
    for line in lines:
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            out_lines.append(line)
            continue
        if (entry.get("kind") or "click") != "click" or not entry.get("points"):
            out_lines.append(line)
            continue
        counts["total"] += 1
        if skip_reviewed and entry.get("boxes_source") == "review":
            counts["skipped"] += 1
            out_lines.append(line)
            continue
        if (
            entry.get("boxes")
            and not force
            and entry.get("width")
            and entry.get("height")
        ):
            counts["skipped"] += 1
            out_lines.append(line)
            continue
        if limit is not None and counts["updated"] >= limit:
            out_lines.append(line)
            continue
        image = resolve_sample_image(sample_root, provider, entry)
        if image is None:
            counts["failed"] += 1
            out_lines.append(line)
            continue
        try:
            proposal = propose_boxes(
                image, entry.get("points"), include_distractors=include_distractors
            )
        except Exception as exc:  # noqa: BLE001 - 跳过不可读/不支持的样本
            counts["failed"] += 1
            if verbose:
                print(f"skip {entry.get('label')}: {exc}")
            out_lines.append(line)
            continue
        if not proposal["prompt_boxes"]:
            counts["failed"] += 1
            out_lines.append(line)
            continue
        width = int(entry.get("width") or 0)
        height = int(entry.get("height") or 0)
        if not width or not height:
            try:
                from PIL import Image

                with Image.open(image) as img:
                    width, height = img.size
            except Exception:  # noqa: BLE001
                counts["failed"] += 1
                out_lines.append(line)
                continue
        boxes = normalize_boxes(boxes_from_proposal(proposal), width, height)
        entry["boxes"] = boxes
        entry["width"] = width
        entry["height"] = height
        entry["photo_start"] = proposal["photo_start"]
        entry["boxes_source"] = "auto"
        counts["updated"] += 1
        out_lines.append(json.dumps(entry, ensure_ascii=False))
        if verbose:
            print(
                f"backfilled {entry.get('label')}: "
                f"{len(proposal['prompt_boxes'])} prompt, "
                f"{len(proposal['target_boxes'])} target, "
                f"{len(proposal['glyph_boxes'])} distractors",
                flush=True,
            )
    tmp = index_path.with_name(".index.jsonl.tmp")
    tmp.write_text("\n".join(out_lines) + ("\n" if out_lines else ""), encoding="utf-8")
    os.chmod(tmp, 0o600)
    tmp.replace(index_path)
    return counts


def clean_stored_boxes(
    sample_root: Path,
    provider: str = "atrust",
    *,
    backup_path: Path | None = None,
    verbose: bool = True,
) -> dict:
    """就地清理已保存样本中的嵌套/重复字形框，保留目标顺序等元数据。"""
    directory = provider_dir(sample_root, provider)
    index_path = directory / "index.jsonl"
    try:
        lines = index_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return {"total": 0, "updated": 0, "boxes_before": 0, "boxes_after": 0}
    if backup_path is not None:
        backup_path.parent.mkdir(parents=True, exist_ok=True)
        backup_path.write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
        )
    counts = {"total": 0, "updated": 0, "boxes_before": 0, "boxes_after": 0}
    out_lines = []
    for line in lines:
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            out_lines.append(line)
            continue
        if (entry.get("kind") or "click") != "click" or not entry.get("boxes"):
            out_lines.append(line)
            continue
        counts["total"] += 1
        before = entry.get("boxes") or []
        after = dedupe_glyph_boxes(before, points=entry.get("points") or [])
        counts["boxes_before"] += sum(
            1 for box in before if box.get("role") == "glyph"
        )
        counts["boxes_after"] += sum(
            1 for box in after if box.get("role") == "glyph"
        )
        if len(after) != len(before):
            entry["boxes"] = after
            counts["updated"] += 1
            if verbose:
                print(
                    f"cleaned {entry.get('label')}: {len(before)} -> {len(after)} boxes",
                    flush=True,
                )
        out_lines.append(json.dumps(entry, ensure_ascii=False))
    if counts["updated"]:
        tmp = index_path.with_name(".index.jsonl.tmp")
        tmp.write_text(
            "\n".join(out_lines) + ("\n" if out_lines else ""), encoding="utf-8"
        )
        os.chmod(tmp, 0o600)
        tmp.replace(index_path)
    return counts


def repair_auto_boxes(
    sample_root: Path,
    provider: str = "atrust",
    *,
    backup_path: Path | None = None,
    verbose: bool = True,
) -> dict:
    """用背景残差修复 auto 样本：去掉多余框、补齐缺失字形框到 6 个。"""
    import cv2
    import numpy as np

    from .. import backgrounds

    model = backgrounds.load_default_background_model()
    directory = provider_dir(sample_root, provider)
    index_path = directory / "index.jsonl"
    try:
        lines = index_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return {"total": 0, "updated": 0, "boxes_before": 0, "boxes_after": 0}
    if backup_path is not None:
        backup_path.parent.mkdir(parents=True, exist_ok=True)
        backup_path.write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
        )
    counts = {"total": 0, "updated": 0, "boxes_before": 0, "boxes_after": 0}
    if model is None:
        return counts
    out_lines = []
    for line in lines:
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            out_lines.append(line)
            continue
        if (
            (entry.get("kind") or "click") != "click"
            or entry.get("boxes_source") != "auto"
            or not entry.get("boxes")
        ):
            out_lines.append(line)
            continue
        glyphs = [box for box in entry["boxes"] if box.get("role") == "glyph"]
        if len(glyphs) == 6:
            out_lines.append(line)
            continue
        image_path = resolve_sample_image(sample_root, provider, entry)
        if image_path is None:
            out_lines.append(line)
            continue
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            out_lines.append(line)
            continue
        template = backgrounds.match_background(image, model)
        if template is None:
            out_lines.append(line)
            continue
        counts["total"] += 1
        counts["boxes_before"] += len(glyphs)
        diff, mask = backgrounds.residual_mask(image, template, threshold=25)
        targets = [box for box in glyphs if box.get("target_order") is not None]
        distractors = [box for box in glyphs if box.get("target_order") is None]

        def residual_score(box):
            x1, y1, x2, y2 = box["box"]
            crop = diff[max(0, y1) : y2 + 1, max(0, x1) : x2 + 1]
            return float((crop >= 25).mean()) if crop.size else 0.0

        if len(glyphs) > 6:
            distractors.sort(key=residual_score, reverse=True)
            distractors = distractors[: max(0, 6 - len(targets))]
        new_glyphs = targets + distractors
        if len(new_glyphs) < 6:
            binary = mask.astype(np.uint8)
            binary = cv2.morphologyEx(
                binary,
                cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
            )
            component_count, labels, stats, _ = cv2.connectedComponentsWithStats(
                binary, 8
            )
            components = []
            for k in range(1, component_count):
                x, y, w, h, area = stats[k]
                if area < 25 or w < 5 or h < 5 or w > 80 or h > 80:
                    continue
                score = float(diff[labels == k].sum())
                components.append((score, [int(x), int(y), int(x + w - 1), int(y + h - 1)]))
            components.sort(key=lambda item: item[0], reverse=True)
            existing = [box["box"] for box in new_glyphs]
            for _score, box in components:
                if len(new_glyphs) >= 6:
                    break
                if any(_is_duplicate_box(box, item) for item in existing):
                    continue
                new_glyphs.append(
                    {
                        "role": "glyph",
                        "box": box,
                        "source": "residual",
                    }
                )
                existing.append(box)
        if len(new_glyphs) != len(glyphs):
            entry["boxes"] = [
                box for box in entry["boxes"] if box.get("role") != "glyph"
            ] + new_glyphs
            counts["boxes_after"] += len(new_glyphs)
            counts["updated"] += 1
            if verbose:
                print(
                    f"repaired {entry.get('label')}: {len(glyphs)} -> {len(new_glyphs)} boxes",
                    flush=True,
                )
        else:
            counts["boxes_after"] += len(glyphs)
        out_lines.append(json.dumps(entry, ensure_ascii=False))
    if counts["updated"]:
        tmp = index_path.with_name(".index.jsonl.tmp")
        tmp.write_text(
            "\n".join(out_lines) + ("\n" if out_lines else ""), encoding="utf-8"
        )
        os.chmod(tmp, 0o600)
        tmp.replace(index_path)
    return counts


def export_boxes(*args, **kwargs) -> dict:
    """兼容入口：实际导出逻辑位于 :mod:`clickcaptcha.labeler.box_export`。"""
    from .box_export import export_boxes as _export_boxes

    return _export_boxes(*args, **kwargs)
