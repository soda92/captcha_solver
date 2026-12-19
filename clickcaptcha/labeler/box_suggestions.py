"""点击模型建议评分：判断人工最终点是否接受建议、区分轻度修正与换字形。"""

from __future__ import annotations

import math


CLICK_SUGGESTION_RADIUS = 6.0
CLICK_SUGGESTION_PADDING = 3.0


def _click_point_accepted(
    point,
    box,
    suggested_point,
    *,
    padding: float,
    tolerance: float,
) -> bool:
    """单个点是否接受模型建议：优先按与建议点的距离判断，旧数据回退到框判断。"""
    if not isinstance(point, (list, tuple)) or len(point) < 2:
        return False
    try:
        px, py = float(point[0]), float(point[1])
    except (TypeError, ValueError):
        return False
    if isinstance(suggested_point, (list, tuple)) and len(suggested_point) >= 2:
        try:
            sx, sy = float(suggested_point[0]), float(suggested_point[1])
        except (TypeError, ValueError):
            return False
        return math.hypot(px - sx, py - sy) <= tolerance
    if not isinstance(box, (list, tuple)) or len(box) < 4:
        return False
    try:
        x1, y1, x2, y2 = (float(v) for v in box[:4])
    except (TypeError, ValueError):
        return False
    return (
        x1 - padding <= px <= x2 + padding
        and y1 - padding <= py <= y2 + padding
    )


def click_suggestion_outcome(
    points: list[list[int]],
    suggestion_boxes: list[list[int]],
    suggestion_points: list[list[int]] | None = None,
    *,
    padding: float = CLICK_SUGGESTION_PADDING,
    tolerance: float = CLICK_SUGGESTION_RADIUS,
) -> str:
    """判断人工最终点击是否接受模型建议。

    三个点都靠近模型建议点（默认 6 px）才算 accepted；缺少建议点的旧数据
    回退到“落在对应检测框 ±3 px 内”的兼容判断。
    """
    if len(points) != 3:
        return "edited"
    has_points = isinstance(suggestion_points, list) and len(suggestion_points) >= 3
    has_boxes = isinstance(suggestion_boxes, list) and len(suggestion_boxes) >= 3
    if not has_points and not has_boxes:
        return "edited"
    outcomes = click_suggestion_point_outcomes(
        points,
        suggestion_boxes or [],
        suggestion_points,
        padding=padding,
        tolerance=tolerance,
    )
    return "accepted" if all(item == "accepted" for item in outcomes) else "edited"


def click_suggestion_point_outcomes(
    points: list[list[int]],
    suggestion_boxes: list[list[int]],
    suggestion_points: list[list[int]] | None = None,
    *,
    padding: float = CLICK_SUGGESTION_PADDING,
    tolerance: float = CLICK_SUGGESTION_RADIUS,
) -> list[str]:
    """逐个点击位置判断是否接受模型建议，区分轻度修正和换到另一个字形。"""
    outcomes: list[str] = []
    for index in range(3):
        point = points[index] if index < len(points) else None
        box = (
            suggestion_boxes[index]
            if isinstance(suggestion_boxes, list)
            and index < len(suggestion_boxes)
            else None
        )
        suggested = (
            suggestion_points[index]
            if isinstance(suggestion_points, list)
            and index < len(suggestion_points)
            else None
        )
        accepted = _click_point_accepted(
            point,
            box,
            suggested,
            padding=padding,
            tolerance=tolerance,
        )
        outcomes.append("accepted" if accepted else "edited")
    return outcomes


def evaluate_saved_click_suggestion(
    entry: dict,
) -> tuple[str | None, list[str] | None]:
    """根据当前最终点和已保存的模型建议重新计算接受/修改状态。"""
    stored_outcome = entry.get("suggestion_outcome")
    stored_points = entry.get("suggestion_point_outcomes")
    if not any(
        entry.get(key)
        for key in (
            "suggestion_outcome",
            "suggestion_point_outcomes",
            "suggestion_points",
            "suggestion_boxes",
            "suggestion_model",
        )
    ):
        return None, None
    points = entry.get("points") or []
    suggestion_points = entry.get("suggestion_points") or []
    boxes = entry.get("suggestion_boxes") or []
    if len(points) == 3 and (
        len(suggestion_points) >= 3 or len(boxes) >= 3
    ):
        return (
            click_suggestion_outcome(points, boxes, suggestion_points),
            click_suggestion_point_outcomes(points, boxes, suggestion_points),
        )
    outcome = stored_outcome if stored_outcome in ("accepted", "edited") else None
    outcomes = stored_points if isinstance(stored_points, list) else None
    return outcome, outcomes


def normalize_click_suggestion(payload, points: list[list[int]]) -> dict | None:
    """校验前端提交的模型建议并计算 accepted / edited 结果。"""
    if not isinstance(payload, dict):
        return None
    raw_boxes = payload.get("boxes")
    if not isinstance(raw_boxes, list) or len(raw_boxes) != 3:
        return None
    boxes: list[list[int]] = []
    for item in raw_boxes:
        if not isinstance(item, (list, tuple)) or len(item) < 4:
            return None
        try:
            boxes.append([int(round(float(v))) for v in item[:4]])
        except (TypeError, ValueError):
            return None
    raw_points = payload.get("points") or []
    suggestion_points = []
    if isinstance(raw_points, list):
        for point in raw_points[:3]:
            if isinstance(point, (list, tuple)) and len(point) >= 2:
                try:
                    suggestion_points.append(
                        [int(round(float(point[0]))), int(round(float(point[1])))]
                    )
                except (TypeError, ValueError):
                    continue
    confidence = payload.get("confidence")
    try:
        confidence_value = round(float(confidence), 3)
    except (TypeError, ValueError):
        confidence_value = None

    def clean_scores(key):
        raw = payload.get(key) or []
        if not isinstance(raw, list):
            return []
        result = []
        for value in raw[:3]:
            try:
                result.append(round(float(value), 3))
            except (TypeError, ValueError):
                return []
        return result

    point_confidences = clean_scores("point_confidences")
    point_margins = clean_scores("point_assignment_margins") or clean_scores(
        "point_margins"
    )
    point_outcomes = click_suggestion_point_outcomes(
        points, boxes, suggestion_points
    )
    return {
        "model": str(payload.get("model") or "")[:64],
        "confidence": confidence_value,
        "points": suggestion_points,
        "boxes": boxes,
        "outcome": click_suggestion_outcome(points, boxes, suggestion_points),
        "point_confidences": point_confidences,
        "point_margins": point_margins,
        "point_outcomes": point_outcomes,
    }
