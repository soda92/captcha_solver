"""aTrust YOLO 字形检测器加载与场景候选框推理。"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from clickcaptcha.labeler.geometry import dedupe_detection_boxes


MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def default_model_path() -> Path:
    for name in ("atrust_yolo.pt", "atrust_yolo_smoke2.pt"):
        path = MODELS_DIR / name
        if path.is_file():
            return path
    return MODELS_DIR / "atrust_yolo_smoke2.pt"


def load_yolo(path: Path | str):
    try:
        from ultralytics import YOLO
    except ImportError as exc:  # pragma: no cover - 可选依赖
        raise RuntimeError(
            "ultralytics not installed; install it or use the existing model"
        ) from exc
    if not Path(path).is_file():
        raise FileNotFoundError(f"YOLO model not found: {path}")
    return YOLO(str(path))


def detect_boxes(
    model,
    scene_bgr: np.ndarray,
    *,
    conf: float = 0.15,
    iou: float = 0.5,
    imgsz: int = 416,
    device: str = "cpu",
    max_candidates: int = 6,
) -> list[tuple[float, float, float, float, float]]:
    """在场景裁剪图上运行 YOLO；去重后返回 [(x1, y1, x2, y2, confidence)]。"""
    if scene_bgr.size == 0:
        return []
    result = model.predict(
        scene_bgr,
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        device=device,
        verbose=False,
    )[0]
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []
    xyxy = boxes.xyxy.cpu().numpy()
    scores = boxes.conf.cpu().numpy()
    ordered = [
        (
            float(x1),
            float(y1),
            float(x2),
            float(y2),
            float(score),
        )
        for (x1, y1, x2, y2), score in zip(xyxy, scores)
    ]
    return dedupe_detection_boxes(ordered, max_boxes=max_candidates)
