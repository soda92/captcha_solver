"""YOLO/热力图检测器加载与推理（盒子提议用，可选依赖延迟导入）。"""

from __future__ import annotations

import logging
from pathlib import Path

from .geometry import dedupe_detection_boxes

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
DEFAULT_YOLO_NAMES = ("atrust_yolo.pt", "atrust_yolo_smoke2.pt")


def _yolo_models_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "models"


def list_proposal_yolo_models() -> list[dict]:
    """列出可选的 aTrust YOLO 字形检测器（models 目录下的 atrust_yolo*.pt）。"""
    models = _yolo_models_dir()
    if not models.is_dir():
        return []
    paths = [
        path
        for path in models.iterdir()
        if path.is_file()
        and path.name.startswith("atrust_yolo")
        and path.suffix == ".pt"
    ]

    def rank(path: Path) -> tuple[int, str]:
        if path.name in DEFAULT_YOLO_NAMES:
            return (DEFAULT_YOLO_NAMES.index(path.name), path.name)
        return (len(DEFAULT_YOLO_NAMES), path.name)

    default_name = _default_proposal_yolo_name()
    return [
        {
            "id": path.name,
            "name": path.stem,
            "default": path.name == default_name,
            "experimental": path.name not in DEFAULT_YOLO_NAMES,
        }
        for path in sorted(paths, key=rank)
    ]


def _default_proposal_yolo_name() -> str | None:
    models = _yolo_models_dir()
    for name in DEFAULT_YOLO_NAMES:
        if (models / name).is_file():
            return name
    return None


def resolve_proposal_yolo(name: str | None = None) -> Path | None:
    """解析默认或显式指定的 YOLO 检测器；拒绝目录穿越和未知文件名。"""
    models = _yolo_models_dir()
    if name:
        clean = str(name).strip()
        if (
            not clean
            or Path(clean).name != clean
            or not clean.startswith("atrust_yolo")
            or not clean.endswith(".pt")
        ):
            return None
        path = models / clean
        return path if path.is_file() else None
    default_name = _default_proposal_yolo_name()
    return models / default_name if default_name else None


def _load_proposal_yolo(name: str | None = None):
    """如果已有训练好的 YOLO 字形检测器，则加载指定或默认模型。"""
    try:
        from ultralytics import YOLO
    except ImportError:
        return None
    path = resolve_proposal_yolo(name)
    if path is None:
        return None
    key = f"{path}:{path.stat().st_mtime_ns}"
    if key not in _YOLO_CACHE:
        try:
            _YOLO_CACHE.clear()
            _YOLO_CACHE[key] = YOLO(str(path))
        except Exception as exc:  # noqa: BLE001 - 损坏的检查点
            logger.debug("could not load YOLO %s: %s", path, exc)
            return None
    return _YOLO_CACHE.get(key)


def load_proposal_yolo_model(name: str | None = None):
    """公开的 YOLO 模型加载入口（供 /api/detect 复用缓存）。"""
    return _load_proposal_yolo(name)


def _detect_yolo_boxes(
    model, scene_bgr, *, conf: float = 0.15, imgsz: int = 416, max_boxes: int = 6
) -> list[tuple[float, float, float, float, float]]:
    """在场景裁剪图上运行 YOLO，去重后按置信度返回最多 max_boxes 个框。"""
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
    ordered = [
        (float(x1), float(y1), float(x2), float(y2), float(score))
        for (x1, y1, x2, y2), score in zip(xyxy, scores)
    ]
    return dedupe_detection_boxes(ordered, max_boxes=max_boxes)
