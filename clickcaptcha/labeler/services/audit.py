"""结构化标注审计日志：记录模型建议与人工最终结果的差异。"""

from __future__ import annotations

import json
import math


def point_distances(points: list, suggestion_points: list) -> list[float | None]:
    """计算前三个点到参考点的距离（像素），缺失或非法坐标返回 None。"""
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


def audit_event(logger, event: str, **fields) -> None:
    """写入可检索的 ``labeler_audit`` JSON 日志行。"""
    payload = {"event": event, **fields}
    logger.info(
        "labeler_audit %s",
        json.dumps(payload, ensure_ascii=False, sort_keys=True),
    )
