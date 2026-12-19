"""aTrust 固定背景模板：聚类、背景差分与前景字形清理。

aTrust 网关的验证码照片来自有限的几种固定背景。把同类型样本按像素取中位数
即可重建无字形背景图，再用当前图与背景模板的差分掩码把照片区域中的背景替换
为纯灰，保留白色/描边字形像素，从而显著改善检测器与模板匹配。

    uv run --extra click python -m clickcaptcha.backgrounds build \
        --samples datasets --provider atrust
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

THUMB_WIDTH = 34
THUMB_HEIGHT = 20
DEFAULT_DISTANCE_THRESHOLD = 18.0
DEFAULT_CLEAN_THRESHOLD = 20
DEFAULT_FILL_VALUE = 128
MODEL_VERSION = 1


@dataclass
class BackgroundTemplate:
    """一种固定背景的中位数模板与低分辨率匹配特征。"""

    index: int
    template: np.ndarray
    thumbnail: np.ndarray
    mask: np.ndarray
    count: int


@dataclass
class BackgroundModel:
    """由若干固定背景类型组成的背景模板集合。"""

    templates: list[BackgroundTemplate]
    distance_threshold: float = DEFAULT_DISTANCE_THRESHOLD
    fill_value: int = DEFAULT_FILL_VALUE


def default_background_model_path() -> Path:
    return Path(__file__).resolve().parent / "models" / "atrust_backgrounds.npz"


def _thumbnail_features(photo: np.ndarray):
    """把照片缩成小图，并遮住最亮的约 28% 像素（通常是白色字形）。"""
    import cv2

    small = cv2.resize(
        photo, (THUMB_WIDTH, THUMB_HEIGHT), interpolation=cv2.INTER_AREA
    ).astype(np.float32)
    luminance = small.mean(axis=2)
    mask = luminance < np.percentile(luminance, 72)
    return small, mask


def _thumbnail_distance(a, a_mask, b, b_mask) -> float:
    both = a_mask & b_mask
    if int(both.sum()) < 40:
        return float("inf")
    return float(np.abs(a[both] - b[both]).mean())


def _build_templates_from_groups(groups, samples):
    templates: list[BackgroundTemplate] = []
    for index, indices in enumerate(groups):
        if not indices:
            continue
        stack = np.stack([samples[i]["photo"] for i in indices]).astype(np.uint8)
        median = np.median(stack, axis=0).astype(np.uint8)
        thumb, mask = _thumbnail_features(median)
        templates.append(
            BackgroundTemplate(
                index=len(templates),
                template=median,
                thumbnail=thumb,
                mask=mask,
                count=len(indices),
            )
        )
    return templates


def build_background_model(
    samples_root: Path,
    provider: str = "atrust",
    *,
    distance_threshold: float = DEFAULT_DISTANCE_THRESHOLD,
    min_cluster_size: int = 3,
    iterations: int = 2,
) -> BackgroundModel:
    """从样本库构建固定背景模板（按照片尺寸分组，中位数重建背景）。"""
    import cv2

    from clickcaptcha.labeler.config import default_samples
    from clickcaptcha.labeler.store import load_index
    from clickcaptcha.solver import caption_start

    root = samples_root or default_samples()
    samples = []
    for entry in load_index(root, provider):
        if (entry.get("kind") or "click") != "click" or not entry.get("_file"):
            continue
        image = cv2.imread(str(entry["_file"]), cv2.IMREAD_COLOR)
        if image is None:
            continue
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        start = int(entry.get("photo_start") or caption_start(gray))
        if start <= 0 or start >= image.shape[0]:
            continue
        photo = image[:start]
        thumb, mask = _thumbnail_features(photo)
        sample = {
            "photo": photo,
            "shape": (photo.shape[0], photo.shape[1]),
            "thumb": thumb,
            "mask": mask,
        }
        samples.append(sample)

    # 按照片尺寸分别聚类，避免不同高度版本被混进同一个中位数模板。
    indexed_groups: dict[tuple[int, int], list[tuple[int, dict]]] = {}
    for index, sample in enumerate(samples):
        indexed_groups.setdefault(sample["shape"], []).append((index, sample))

    groups: list[list[int]] = []
    for items in indexed_groups.values():
        cluster_items: list[dict] = []
        for index, item in items:
            best = None
            best_distance = distance_threshold
            for cluster in cluster_items:
                distance = _thumbnail_distance(
                    item["thumb"],
                    item["mask"],
                    cluster["rep_thumb"],
                    cluster["rep_mask"],
                )
                if distance < best_distance:
                    best_distance = distance
                    best = cluster
            if best is None:
                cluster_items.append(
                    {
                        "rep_thumb": item["thumb"],
                        "rep_mask": item["mask"],
                        "indices": [index],
                    }
                )
            else:
                best["indices"].append(index)
        groups.extend(
            cluster["indices"]
            for cluster in cluster_items
            if len(cluster["indices"]) >= min_cluster_size
        )

    templates = _build_templates_from_groups(groups, samples)
    for _ in range(max(0, iterations)):
        new_groups: list[list[int]] = [[] for _ in templates]
        for index, sample in enumerate(samples):
            best_index = None
            best_distance = distance_threshold
            for template in templates:
                if template.template.shape != sample["photo"].shape:
                    continue
                distance = _thumbnail_distance(
                    sample["thumb"],
                    sample["mask"],
                    template.thumbnail,
                    template.mask,
                )
                if distance < best_distance:
                    best_distance = distance
                    best_index = template.index
            if best_index is not None:
                new_groups[best_index].append(index)
        filtered = [group for group in new_groups if len(group) >= min_cluster_size]
        if not filtered:
            break
        templates = _build_templates_from_groups(filtered, samples)
    return BackgroundModel(templates=templates, distance_threshold=distance_threshold)


def save_background_model(model: BackgroundModel, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {
        "meta": np.array(
            json.dumps(
                {
                    "version": MODEL_VERSION,
                    "distance_threshold": model.distance_threshold,
                    "fill_value": model.fill_value,
                    "count": len(model.templates),
                }
            )
        )
    }
    for index, template in enumerate(model.templates):
        arrays[f"template_{index}"] = template.template
        arrays[f"thumbnail_{index}"] = template.thumbnail
        arrays[f"mask_{index}"] = template.mask
        arrays[f"count_{index}"] = np.array([template.count], dtype=np.int64)
    np.savez_compressed(path, **arrays)


def load_background_model(path: Path) -> BackgroundModel:
    data = np.load(Path(path), allow_pickle=False)
    meta = json.loads(str(data["meta"].item()))
    templates = []
    for index in range(int(meta.get("count", 0))):
        templates.append(
            BackgroundTemplate(
                index=index,
                template=np.array(data[f"template_{index}"], dtype=np.uint8),
                thumbnail=np.array(data[f"thumbnail_{index}"], dtype=np.float32),
                mask=np.array(data[f"mask_{index}"], dtype=bool),
                count=int(data[f"count_{index}"][0]),
            )
        )
    return BackgroundModel(
        templates=templates,
        distance_threshold=float(
            meta.get("distance_threshold", DEFAULT_DISTANCE_THRESHOLD)
        ),
        fill_value=int(meta.get("fill_value", DEFAULT_FILL_VALUE)),
    )


_DEFAULT_MODEL_CACHE: dict[str, object] = {}


def load_default_background_model() -> BackgroundModel | None:
    path = default_background_model_path()
    if not path.is_file():
        return None
    key = f"{path}:{path.stat().st_mtime_ns}"
    if key not in _DEFAULT_MODEL_CACHE:
        try:
            _DEFAULT_MODEL_CACHE.clear()
            _DEFAULT_MODEL_CACHE[key] = load_background_model(path)
        except Exception:
            return None
    return _DEFAULT_MODEL_CACHE.get(key)  # type: ignore[return-value]


def match_background(
    image_bgr: np.ndarray, model: BackgroundModel | None
) -> BackgroundTemplate | None:
    """为当前验证码图片匹配最接近的固定背景模板；不匹配返回 None。"""
    if model is None or not model.templates:
        return None
    import cv2

    from clickcaptcha.solver import caption_start

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    start = caption_start(gray)
    if start <= 0 or start >= image_bgr.shape[0]:
        return None
    photo = image_bgr[:start]
    thumb, mask = _thumbnail_features(photo)
    best = None
    best_distance = model.distance_threshold
    for template in model.templates:
        if template.template.shape != photo.shape:
            continue
        distance = _thumbnail_distance(
            thumb, mask, template.thumbnail, template.mask
        )
        if distance < best_distance:
            best_distance = distance
            best = template
    return best


def _luminance_difference(photo: np.ndarray, template: np.ndarray) -> np.ndarray:
    """用灰度亮度差消除同一背景图的整体色调/max-channel 偏移。"""
    import cv2

    photo_gray = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY).astype(np.int16)
    template_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY).astype(np.int16)
    return np.abs(photo_gray - template_gray)


def _display_residual_maps(
    photo: np.ndarray, template: np.ndarray, threshold: int
) -> tuple[np.ndarray, np.ndarray]:
    """用于透明预览的残差：结合灰度差与颜色差，保留亮色天空上的浅色字形。

    如果整张图的颜色差普遍很大（同一背景被整体调色/染色），则退回灰度差，
    避免把整片染色背景当成前景。
    """
    gray_diff = _luminance_difference(photo, template)
    color_diff = np.max(
        np.abs(photo.astype(np.int16) - template.astype(np.int16)), axis=2
    )
    tinted = float((color_diff >= threshold + 5).mean()) > 0.15
    if tinted:
        diff = gray_diff
        mask = diff >= threshold + 5
    else:
        diff = np.maximum(gray_diff, color_diff)
        mask = diff >= threshold
    return diff, mask


def clean_image(
    image_bgr: np.ndarray,
    model: BackgroundModel | None,
    *,
    threshold: int = DEFAULT_CLEAN_THRESHOLD,
) -> tuple[np.ndarray, np.ndarray | None]:
    """按背景模板生成残差掩码，把非字形背景替换为纯灰。"""
    template = match_background(image_bgr, model)
    if template is None:
        return image_bgr, None
    import cv2

    from clickcaptcha.solver import caption_start

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    start = caption_start(gray)
    photo = image_bgr[:start]
    if photo.shape != template.template.shape:
        return image_bgr, None
    mask = _luminance_difference(photo, template.template) >= threshold
    cleaned = image_bgr.copy()
    filled = np.full_like(photo, model.fill_value if model else DEFAULT_FILL_VALUE)
    filled[mask] = photo[mask]
    cleaned[:start] = filled
    return cleaned, mask


def transparent_image(
    image_bgr: np.ndarray,
    model: BackgroundModel | None,
    *,
    threshold: int = DEFAULT_CLEAN_THRESHOLD,
    dilate: int = 1,
) -> tuple[np.ndarray | None, BackgroundTemplate | None]:
    """生成真透明 RGBA 图：照片区只保留残差字形像素，字幕条保持不透明。"""
    template = match_background(image_bgr, model)
    if template is None:
        return None, None
    import cv2

    from clickcaptcha.solver import caption_start

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    start = caption_start(gray)
    photo = image_bgr[:start]
    if photo.shape != template.template.shape:
        return None, None
    _diff, residual = _display_residual_maps(photo, template.template, threshold)
    mask = residual.astype(np.uint8)
    if dilate > 0:
        size = 2 * dilate + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        mask = cv2.dilate(mask, kernel)
    rgba = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2BGRA)
    alpha = np.zeros(rgba.shape[:2], dtype=np.uint8)
    alpha[:start] = mask * 255
    alpha[start:] = 255
    rgba[:, :, 3] = alpha
    return rgba, template


def residual_mask(
    image_bgr: np.ndarray,
    template: BackgroundTemplate,
    *,
    threshold: int = DEFAULT_CLEAN_THRESHOLD,
) -> tuple[np.ndarray, np.ndarray]:
    """返回 (残差灰度差图, 字形二值掩码)，供背景差分实验使用。"""
    import cv2

    from clickcaptcha.solver import caption_start

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    start = caption_start(gray)
    photo = image_bgr[:start]
    diff = _luminance_difference(photo, template.template)
    return diff.astype(np.uint8), diff >= threshold


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    subparsers = parser.add_subparsers(dest="command", required=True)
    build = subparsers.add_parser("build", help="构建 aTrust 背景模板")
    build.add_argument("--samples", type=Path, default=None)
    build.add_argument("--provider", default="atrust")
    build.add_argument("--out", type=Path, default=default_background_model_path())
    build.add_argument(
        "--distance-threshold", type=float, default=DEFAULT_DISTANCE_THRESHOLD
    )
    build.add_argument("--min-cluster-size", type=int, default=3)
    info = subparsers.add_parser("info", help="查看已保存的背景模板信息")
    info.add_argument("--model", type=Path, default=default_background_model_path())
    args = parser.parse_args(argv)

    if args.command == "build":
        from clickcaptcha.labeler.config import default_samples

        model = build_background_model(
            args.samples or default_samples(),
            args.provider,
            distance_threshold=args.distance_threshold,
            min_cluster_size=args.min_cluster_size,
        )
        save_background_model(model, args.out)
        summary = {
            "model": str(args.out),
            "templates": len(model.templates),
            "counts": [template.count for template in model.templates],
            "shapes": [
                list(template.template.shape) for template in model.templates
            ],
        }
        print(json.dumps(summary, indent=2))
        return 0
    model = load_background_model(args.model)
    print(
        json.dumps(
            {
                "model": str(args.model),
                "templates": len(model.templates),
                "counts": [template.count for template in model.templates],
                "shapes": [
                    list(template.template.shape) for template in model.templates
                ],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
