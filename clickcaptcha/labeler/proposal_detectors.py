"""YOLO/热力图检测器加载与推理（盒子提议用，可选依赖延迟导入）。"""

from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)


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
