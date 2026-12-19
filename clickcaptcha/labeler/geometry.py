"""点击框提议/审核共用的纯几何工具（不依赖 OpenCV/YOLO）。"""

from __future__ import annotations

import math


def _clamp_box(box, width: int, height: int) -> list[int]:
    x1, y1, x2, y2 = (round(float(v)) for v in box)
    x1 = max(0, min(width - 2, x1))
    y1 = max(0, min(height - 2, y1))
    x2 = max(x1 + 1, min(width - 1, x2))
    y2 = max(y1 + 1, min(height - 1, y2))
    return [x1, y1, x2, y2]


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


def _contains_box(inner, outer) -> bool:
    """inner 是否完全包含在 outer 内。"""
    return (
        inner[0] >= outer[0]
        and inner[1] >= outer[1]
        and inner[2] <= outer[2]
        and inner[3] <= outer[3]
    )


def _point_in_box(px: float, py: float, box) -> bool:
    return box[0] <= px <= box[2] and box[1] <= py <= box[3]


def _is_duplicate_box(a, b, iou_threshold: float = 0.35) -> bool:
    """判断两个框是否在描述同一字形（重叠或完全嵌套）。"""
    if _contains_box(a, b) or _contains_box(b, a):
        return True
    overlap = _iou(a, b)
    if overlap > iou_threshold:
        return True
    acx, acy = (a[0] + a[2]) / 2.0, (a[1] + a[3]) / 2.0
    bcx, bcy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
    if overlap > 0.1 and (
        _point_in_box(acx, acy, b) or _point_in_box(bcx, bcy, a)
    ):
        return True
    return False


def _glyph_priority(item: dict, points=None) -> tuple:
    source = str(item.get("source") or "")
    source_rank = {
        "manual": 0,
        "yolo": 1,
        "detector": 2,
        "match": 3,
        "template": 3,
    }.get(source, 4)
    box = item.get("box") or [0, 0, 0, 0]
    area = max(1, (box[2] - box[0] + 1) * (box[3] - box[1] + 1))
    contains_click = 1
    if points:
        for point in points:
            if not isinstance(point, (list, tuple)) or len(point) < 2:
                continue
            try:
                if _point_in_box(float(point[0]), float(point[1]), box):
                    contains_click = 0
                    break
            except (TypeError, ValueError):
                continue
    else:
        contains_click = 0
    return (contains_click, 0 if item.get("reviewed") else 1, source_rank, area)


def _merge_duplicate_glyph(base: dict, other: dict) -> None:
    if base.get("target_order") is None and other.get("target_order") is not None:
        base["target_order"] = other["target_order"]
        if other.get("angle") is not None:
            base["angle"] = other["angle"]
    elif base.get("target_order") == other.get("target_order"):
        if base.get("angle") is None and other.get("angle") is not None:
            base["angle"] = other["angle"]
    if other.get("reviewed"):
        base["reviewed"] = True
    if not base.get("char") and other.get("char"):
        base["char"] = other["char"]
    if base.get("score") is None and other.get("score") is not None:
        base["score"] = other["score"]


def dedupe_glyph_boxes(boxes: list[dict], points=None) -> list[dict]:
    """去除同一字形的嵌套/重叠框，合并 target_order 等元数据。

    提示框保持不变；对 glyph 框优先保留包含点击点的框，其次按人工/模型/检测器/
    模板匹配的优先级选择几何框，并把被合并框的目标顺序和角度转移到保留框上。
    """
    items = [dict(item) for item in boxes or []]
    glyph_indices = [
        index
        for index, item in enumerate(items)
        if item.get("role") == "glyph" and isinstance(item.get("box"), list)
    ]
    if not glyph_indices:
        return items
    ordered = sorted(
        glyph_indices, key=lambda index: _glyph_priority(items[index], points)
    )
    kept: list[dict] = []
    for index in ordered:
        record = dict(items[index])
        record["box"] = list(record["box"])
        matched = None
        for group in kept:
            if not _is_duplicate_box(record["box"], group["record"]["box"]):
                continue
            if (
                record.get("target_order") is not None
                and group["record"].get("target_order") is not None
                and record.get("target_order") != group["record"].get("target_order")
            ):
                continue
            matched = group
            break
        if matched is None:
            kept.append({"anchor": index, "indices": {index}, "record": record})
        else:
            matched["indices"].add(index)
            matched["anchor"] = min(matched["anchor"], index)
            _merge_duplicate_glyph(matched["record"], record)
    by_anchor = {group["anchor"]: group for group in kept}
    dropped = set()
    for group in kept:
        for index in group["indices"]:
            if index != group["anchor"]:
                dropped.add(index)
    result = []
    for index, item in enumerate(items):
        if index in dropped:
            continue
        if index in by_anchor:
            result.append(by_anchor[index]["record"])
        else:
            result.append(item)
    return result


def dedupe_detection_boxes(
    boxes: list[tuple], *, max_boxes: int | None = None, iou_threshold: float = 0.35
) -> list[tuple]:
    """对按置信度排序的检测框去重，并可选限制最大数量。"""
    ordered = sorted(
        boxes, key=lambda item: -(item[4] if len(item) > 4 else 0.0)
    )
    kept: list[tuple] = []
    for item in ordered:
        box = item[:4]
        if any(
            _is_duplicate_box(box, existing[:4], iou_threshold)
            for existing in kept
        ):
            continue
        kept.append(item)
        if max_boxes is not None and len(kept) >= max_boxes:
            break
    return kept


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
