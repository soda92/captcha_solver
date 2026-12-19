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

import hashlib
import json
import logging
import math
import os
import statistics
from pathlib import Path

from .store import load_index, provider_dir, resolve_sample_image

BOX_ROLES = ("prompt", "glyph")

logger = logging.getLogger(__name__)


def _clamp_box(box, width: int, height: int) -> list[int]:
    x1, y1, x2, y2 = (round(float(v)) for v in box)
    x1 = max(0, min(width - 2, x1))
    y1 = max(0, min(height - 2, y1))
    x2 = max(x1 + 1, min(width - 1, x2))
    y2 = max(y1 + 1, min(height - 1, y2))
    return [x1, y1, x2, y2]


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


def _rotated_aabb(cx: float, cy: float, width: float, height: float, angle: float):
    rad = math.radians(angle)
    cos_a, sin_a = math.cos(rad), math.sin(rad)
    points = []
    for dx, dy in (
        (-width / 2, -height / 2),
        (width / 2, -height / 2),
        (width / 2, height / 2),
        (-width / 2, height / 2),
    ):
        points.append((cx + dx * cos_a - dy * sin_a, cy + dx * sin_a + dy * cos_a))
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return [min(xs), min(ys), max(xs), max(ys)]


def _iou(a: list[int], b: list[int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    if ix2 < ix1 or iy2 < iy1:
        return 0.0
    inter = (ix2 - ix1 + 1) * (iy2 - iy1 + 1)
    area_a = (a[2] - a[0] + 1) * (a[3] - a[1] + 1)
    area_b = (b[2] - b[0] + 1) * (b[3] - b[1] + 1)
    return inter / max(1, area_a + area_b - inter)


_DETECTOR_CACHE: dict[str, object] = {}


def _load_proposal_detector():
    try:
        from ..detect import load_detector
    except ImportError:
        return None
    models = Path(__file__).resolve().parents[1] / "models"
    for name in ("detector_ft.pt", "detector.pt"):
        path = models / name
        if not path.is_file():
            continue
        key = f"{path}:{path.stat().st_mtime_ns}"
        if key not in _DETECTOR_CACHE:
            try:
                _DETECTOR_CACHE.clear()
                _DETECTOR_CACHE[key] = load_detector(path)
            except Exception as exc:  # noqa: BLE001 - 损坏的检查点
                logger.debug("could not load %s: %s", path, exc)
                continue
        return _DETECTOR_CACHE.get(key)
    return None


_YOLO_CACHE: dict[str, object] = {}


def _load_proposal_yolo():
    """如果已有训练好的 YOLO 字形检测器，则加载它。"""
    try:
        from ultralytics import YOLO
    except ImportError:
        return None
    models = Path(__file__).resolve().parents[1] / "models"
    for name in ("atrust_yolo.pt", "atrust_yolo_smoke2.pt"):
        path = models / name
        if not path.is_file():
            continue
        key = f"{path}:{path.stat().st_mtime_ns}"
        if key not in _YOLO_CACHE:
            try:
                _YOLO_CACHE.clear()
                _YOLO_CACHE[key] = YOLO(str(path))
            except Exception as exc:  # noqa: BLE001 - 损坏的检查点
                logger.debug("could not load YOLO %s: %s", path, exc)
                continue
        return _YOLO_CACHE.get(key)
    return None


def _detect_yolo_boxes(
    model, scene_bgr, *, conf: float = 0.15, imgsz: int = 416
) -> list[tuple[float, float, float, float, float]]:
    """在场景裁剪图上运行 YOLO，并按置信度排序返回框。"""
    if scene_bgr.size == 0:
        return []
    result = model.predict(
        scene_bgr,
        imgsz=imgsz,
        conf=conf,
        iou=0.5,
        device="cpu",
        verbose=False,
    )[0]
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []
    xyxy = boxes.xyxy.cpu().numpy()
    scores = boxes.conf.cpu().numpy()
    return sorted(
        (
            (float(x1), float(y1), float(x2), float(y2), float(score))
            for (x1, y1, x2, y2), score in zip(xyxy, scores)
        ),
        key=lambda item: -item[4],
    )


def _point_box_distance(px: float, py: float, box) -> float:
    x1, y1, x2, y2 = box[:4]
    dx = max(x1 - px, 0.0, px - x2)
    dy = max(y1 - py, 0.0, py - y2)
    return math.hypot(dx, dy)


def _nearest_yolo_box(
    point: list[int],
    yolo_boxes: list[tuple[float, float, float, float, float]],
    used: set[int],
    max_distance: float = 25.0,
) -> int | None:
    best_index = None
    best_distance = max_distance + 1e-6
    for index, box in enumerate(yolo_boxes):
        if index in used:
            continue
        distance = _point_box_distance(point[0], point[1], box)
        # 框已按置信度排序，因此当距离同样为零时，严格改进会保留
        # 置信度最高的包含框。
        if distance < best_distance:
            best_distance = distance
            best_index = index
    return best_index


def _point_box_cost(point: list[list[int]], box) -> float | None:
    px, py = point[0], point[1]
    outside = _point_box_distance(px, py, box)
    if outside > 25.0:
        return None
    cx = (box[0] + box[2]) / 2.0
    cy = (box[1] + box[3]) / 2.0
    center_distance = math.hypot(px - cx, py - cy)
    # 包含框明显优先于框外的候选；多个框重叠时用框中心距离区分，
    # 避免所有包含框的距离都为 0 时只按置信度取“上面那个”。
    penalty = 1_000_000.0 if outside > 0 else 0.0
    return penalty + outside * 100.0 + center_distance


def _assign_yolo_boxes(
    points: list[list[int]],
    yolo_boxes: list[tuple[float, float, float, float, float]],
    max_distance: float = 25.0,
) -> list[int | None]:
    """把多个点击点全局匹配到互不重复的 YOLO 框（重叠字形场景）。

    对 3 个目标点做小型回溯搜索；同一组框被多个点包含时，按框中心距离
    选择更合适的一个，而不是先到先得地选中高置信度的上层框。
    """
    count = len(points)
    if count == 0:
        return []
    if not yolo_boxes:
        return [None] * count
    costs: list[dict[int, float]] = []
    for point in points:
        point_costs: dict[int, float] = {}
        for index, box in enumerate(yolo_boxes):
            cost = _point_box_cost(point, box)
            if cost is None:
                continue
            # max_distance 生效
            if _point_box_distance(point[0], point[1], box) > max_distance:
                continue
            point_costs[index] = cost
        costs.append(point_costs)
    none_penalty = 1_000_000_000.0
    best_total = float("inf")
    best: list[int | None] = [None] * count

    def visit(index: int, used: set[int], total: float, current: list):
        nonlocal best_total, best
        if total >= best_total:
            return
        if index == count:
            best_total = total
            best = list(current)
            return
        # 也可以不分配（例如检测框数量不足）
        current.append(None)
        visit(index + 1, used, total + none_penalty, current)
        current.pop()
        for box_index, cost in sorted(costs[index].items(), key=lambda item: item[1]):
            if box_index in used:
                continue
            used.add(box_index)
            current.append(box_index)
            visit(index + 1, used, total + cost, current)
            current.pop()
            used.remove(box_index)

    visit(0, set(), 0.0, [])
    return best


def propose_boxes(
    image_path: Path | str,
    points: list[list[int]] | None = None,
    include_distractors: bool = True,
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
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    clean_points = []
    for point in points or []:
        if isinstance(point, (list, tuple)) and len(point) >= 2:
            clean_points.append([int(point[0]), int(point[1])])
    clean_points = clean_points[:3]

    start = caption_start(gray)
    proposal: dict = {
        "prompt_boxes": [],
        "target_boxes": [],
        "glyph_boxes": [],
        "photo_start": int(start) if start > 0 else 0,
    }
    if start <= 0 or start >= height:
        return proposal

    caption, glyph_boxes = caption_templates(gray, start)
    scene = cv2.GaussianBlur(gray[:start].astype(np.float32), (3, 3), 0)
    yolo_boxes: list[tuple[float, float, float, float, float]] = []
    try:
        yolo_model = _load_proposal_yolo()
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


def _crop(image, box: list[int], padding: int):
    x1 = max(0, box[0] - padding)
    y1 = max(0, box[1] - padding)
    x2 = min(image.width, box[2] + 1 + padding)
    y2 = min(image.height, box[3] + 1 + padding)
    return image.crop((x1, y1, x2, y2))


def _yolo_line(box: list[int], width: float, height: float) -> str | None:
    x1, y1, x2, y2 = box
    x1, x2 = max(0.0, float(x1)), min(width, float(x2 + 1))
    y1, y2 = max(0.0, float(y1)), min(height, float(y2 + 1))
    if x2 <= x1 or y2 <= y1:
        return None
    xc = ((x1 + x2) / 2.0) / width
    yc = ((y1 + y2) / 2.0) / height
    w = (x2 - x1) / width
    h = (y2 - y1) / height
    return f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}"


def export_boxes(
    samples_root: Path,
    dest: Path,
    provider: str = "atrust",
    *,
    val_fraction: float = 0.2,
    padding: int = 2,
    reviewed_only: bool = False,
) -> dict:
    """导出 YOLO 场景框 + 提示/目标裁剪图 + pairs.jsonl。

    设置 ``reviewed_only=True`` 时，只导出其存储的所有框都已标记为已审核的样本，
    用于干净数据消融实验和最终训练。
    """
    from PIL import Image

    entries = [
        entry
        for entry in load_index(samples_root, provider)
        if (entry.get("kind") or "click") == "click"
        and entry.get("_file")
        and entry.get("points")
    ]
    dest.mkdir(parents=True, exist_ok=True)
    for sub in (
        "images/train",
        "images/val",
        "labels/train",
        "labels/val",
        "crops/prompt",
        "crops/target",
    ):
        (dest / sub).mkdir(parents=True, exist_ok=True)
    (dest / "data.yaml").write_text(
        "path: .\ntrain: images/train\nval: images/val\nnames:\n  0: glyph\n",
        encoding="utf-8",
    )
    pairs_lines: list[str] = []
    boxes_lines: list[str] = []
    summary = {
        "images": 0,
        "train": 0,
        "val": 0,
        "glyph_boxes": 0,
        "prompt_boxes": 0,
        "pairs": 0,
        "skipped": 0,
        "reviewed_only": reviewed_only,
    }
    for entry in entries:
        sha = str(entry.get("image_sha256") or "")
        image_path = Path(entry["_file"])
        try:
            image = Image.open(image_path).convert("RGB")
        except Exception:  # noqa: BLE001
            summary["skipped"] += 1
            continue
        width, height = image.size
        boxes = entry.get("boxes") or []
        photo_start = int(entry.get("photo_start") or 0)
        if reviewed_only and (
            not boxes or any(not box.get("reviewed") for box in boxes)
        ):
            summary["skipped"] += 1
            continue
        if not boxes:
            try:
                proposal = propose_boxes(image_path, entry.get("points"))
                boxes = boxes_from_proposal(proposal)
                if not photo_start:
                    photo_start = int(proposal.get("photo_start") or 0)
            except Exception:  # noqa: BLE001
                summary["skipped"] += 1
                continue
        boxes = normalize_boxes(boxes, width, height)
        if not boxes:
            summary["skipped"] += 1
            continue
        if not photo_start:
            prompt_y = [b["box"][1] for b in boxes if b["role"] == "prompt"]
            photo_start = min(prompt_y) if prompt_y else height
        scene_height = max(1, min(height, photo_start))
        scene = image.crop((0, 0, width, scene_height))
        val = (
            int(hashlib.sha1(sha.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
            < val_fraction
        )
        split = "val" if val else "train"
        summary[split] += 1
        summary["images"] += 1
        image_name = f"{sha[:12] or image_path.stem}.jpg"
        scene.save(dest / "images" / split / image_name, quality=92)
        yolo_lines: list[str] = []
        for box in boxes:
            if box["role"] != "glyph":
                continue
            if box["box"][1] >= scene_height:
                continue
            clamped = [
                box["box"][0],
                box["box"][1],
                box["box"][2],
                min(box["box"][3], scene_height - 1),
            ]
            line = _yolo_line(clamped, width, scene_height)
            if line:
                yolo_lines.append(line)
                summary["glyph_boxes"] += 1
        if yolo_lines:
            (
                dest / "labels" / split / (image_name.rsplit(".", 1)[0] + ".txt")
            ).write_text("\n".join(yolo_lines) + "\n", encoding="utf-8")

        prompt_chars = normalize_prompt_chars(entry.get("prompt_chars") or [])
        prompts = {
            int(b["order"]): b
            for b in boxes
            if b["role"] == "prompt" and b.get("order")
        }
        targets = {
            int(b["target_order"]): b
            for b in boxes
            if b["role"] == "glyph" and b.get("target_order")
        }
        for order, prompt in sorted(prompts.items()):
            summary["prompt_boxes"] += 1
            prompt_rel = f"crops/prompt/{sha[:12] or image_path.stem}_{order}.png"
            _crop(image, prompt["box"], padding).save(dest / prompt_rel)
            target = targets.get(order)
            if not target:
                continue
            target_rel = f"crops/target/{sha[:12] or image_path.stem}_{order}.png"
            _crop(image, target["box"], padding).save(dest / target_rel)
            record = {
                "sha": sha,
                "order": order,
                "source": prompt_rel,
                "target": target_rel,
                "angle": target.get("angle"),
            }
            if order - 1 < len(prompt_chars):
                record["char"] = prompt_chars[order - 1]
            pairs_lines.append(json.dumps(record, ensure_ascii=False))
            summary["pairs"] += 1
        boxes_lines.append(
            json.dumps(
                {
                    "sha": sha,
                    "width": width,
                    "height": height,
                    "photo_start": photo_start,
                    "prompt_chars": prompt_chars,
                    "boxes": boxes,
                },
                ensure_ascii=False,
            )
        )
    (dest / "pairs.jsonl").write_text(
        "\n".join(pairs_lines) + ("\n" if pairs_lines else ""), encoding="utf-8"
    )
    (dest / "boxes.jsonl").write_text(
        "\n".join(boxes_lines) + ("\n" if boxes_lines else ""), encoding="utf-8"
    )
    (dest / "dataset.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary
