"""样本存储：标签、index.jsonl 处理以及保存逻辑。"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

from PIL import Image


def label_from_points(points: list[list[int]]) -> str:
    """可安全用作文件名的标签，对应 pkg/captchasamples 的 clickLabel。"""
    parts = []
    for x, y in points:
        parts.append(f"x{int(x)}y{int(y)}")
        if sum(len(p) for p in parts) >= 40:
            break
    return "".join(parts)


def sanitize_code(code: str) -> str:
    return "".join(ch for ch in code.strip() if ch.isalnum())[:12]


_IMAGE_SIZE_CACHE: dict[tuple[str, int, int], tuple[int, int]] = {}


def image_dimensions(path: Path) -> tuple[int, int] | None:
    """读取图像宽高（按路径+mtime+大小缓存），读取失败时返回 None。"""
    try:
        stat = path.stat()
    except OSError:
        return None
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    cached = _IMAGE_SIZE_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        with Image.open(path) as image:
            size = (int(image.width), int(image.height))
    except (OSError, ValueError):
        return None
    if len(_IMAGE_SIZE_CACHE) >= 512:
        _IMAGE_SIZE_CACHE.clear()
    _IMAGE_SIZE_CACHE[key] = size
    return size


def provider_dir(samples_root: Path, provider: str) -> Path:
    return samples_root / provider


def load_index(samples_root: Path, provider: str) -> list[dict]:
    path = provider_dir(samples_root, provider) / "index.jsonl"
    entries: list[dict] = []
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                image_file = resolve_sample_image(samples_root, provider, entry)
                entry["_file"] = str(image_file or "")
                # 旧样本/外部导入可能缺少宽高；从图像补齐，避免前端叠加层按错误比例缩放。
                if image_file and (
                    not entry.get("width") or not entry.get("height")
                ):
                    size = image_dimensions(image_file)
                    if size is not None:
                        entry["width"], entry["height"] = size
                entries.append(entry)
    except OSError:
        return []
    return entries


def resolve_sample_image(samples_root: Path, provider: str, entry: dict) -> Path | None:
    directory = provider_dir(samples_root, provider)
    label = str(entry.get("label", ""))
    digest = str(entry.get("image_sha256", ""))[:12]
    candidates = [
        directory / f"{label}_{digest}.png" if label else None,
        directory / f"{digest}.png",
        directory / "unlabeled" / f"{digest}.png",
    ]
    for candidate in candidates:
        if candidate is not None and candidate.is_file():
            return candidate
    return None


def rewrite_index(samples_root: Path, provider: str, drop_sha: str) -> None:
    path = provider_dir(samples_root, provider) / "index.jsonl"
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    kept = []
    for line in lines:
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        if str(entry.get("image_sha256", "")) == drop_sha:
            continue
        kept.append(line)
    tmp = path.with_name(".index.jsonl.tmp")
    tmp.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
    os.chmod(tmp, 0o600)
    tmp.replace(path)


def update_label(
    samples_root: Path, provider: str, sha: str, label: str
) -> Path | None:
    """重写索引中某个样本的标签（并重命名其图像文件）。"""
    directory = provider_dir(samples_root, provider)
    path = directory / "index.jsonl"
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    updated: list[str] = []
    old_file: Path | None = None
    for line in lines:
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            updated.append(line)
            continue
        if str(entry.get("image_sha256", "")) == sha:
            old_file = resolve_sample_image(samples_root, provider, entry)
            entry["label"] = label
            entry.pop("verified", None)
            updated.append(json.dumps(entry, ensure_ascii=False))
        else:
            updated.append(line)
    if old_file is None:
        return None
    target = directory / f"{label}_{sha[:12]}.png"
    if old_file != target and old_file.is_file():
        old_file.rename(target)
    tmp = path.with_name(".index.jsonl.tmp")
    tmp.write_text("\n".join(updated) + ("\n" if updated else ""), encoding="utf-8")
    os.chmod(tmp, 0o600)
    tmp.replace(path)
    return target


def save_sample(
    *,
    sample_root: Path,
    provider: str,
    image_path: Path,
    gateway: str,
    kind: str,
    points: list[list[int]] | None = None,
    code: str | None = None,
    mode: str = "click",
    verified: bool = False,
    extra: dict | None = None,
) -> Path | None:
    """按 vpngui captchasamples 的目录结构保存一个已标注样本。"""
    image_path = Path(image_path)
    data = image_path.read_bytes()
    if not data:
        raise ValueError("empty image")
    digest = hashlib.sha256(data).hexdigest()
    short = digest[:12]
    with Image.open(image_path) as image:
        width, height = image.size

    if kind == "click":
        label = label_from_points(points or [])
        if not label:
            raise ValueError("no points to save")
    else:
        label = sanitize_code(code or "")
        if not label:
            raise ValueError("empty code")

    directory = provider_dir(sample_root, provider)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{label}_{short}.png"
    record = {
        "provider": provider,
        "gateway": gateway,
        "kind": kind,
        "label": label,
        "width": width,
        "height": height,
        "image_sha256": digest,
        "captured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "source": f"labeler:{mode}",
    }
    if verified:
        record["verified"] = True
    if extra:
        record.update(extra)
    if kind == "click":
        record["points"] = [[int(x), int(y)] for x, y in points or []]
    if target.exists():
        image_path.unlink()
        return None
    target.write_bytes(data)
    os.chmod(target, 0o600)
    with (directory / "index.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    os.chmod(directory / "index.jsonl", 0o600)
    image_path.unlink()
    return target


def update_boxes(
    samples_root: Path,
    provider: str,
    sha: str,
    *,
    boxes: list[dict],
    prompt_chars: list[str] | None = None,
    photo_start: int | None = None,
    points: list[list[int]] | None = None,
) -> dict | None:
    """原地更新已保存的点击样本的框以及可选的点击点。"""
    directory = provider_dir(samples_root, provider)
    path = directory / "index.jsonl"
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    updated_lines: list[str] = []
    updated_entry: dict | None = None
    old_file: Path | None = None
    old_label = ""
    for line in lines:
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            updated_lines.append(line)
            continue
        if str(entry.get("image_sha256", "")) == sha:
            old_file = resolve_sample_image(samples_root, provider, entry)
            old_label = str(entry.get("label", ""))
            if points is not None:
                label = label_from_points(points)
                if not label:
                    raise ValueError("no points to save")
                entry["points"] = [[int(x), int(y)] for x, y in points]
                entry["label"] = label
            entry["boxes"] = boxes
            entry["boxes_source"] = "review"
            if entry.get("suggestion_model") or entry.get("suggestion_points") or entry.get("suggestion_boxes"):
                from .box_suggestions import evaluate_saved_click_suggestion

                suggestion_outcome, suggestion_points = evaluate_saved_click_suggestion(
                    entry
                )
                if suggestion_outcome is not None:
                    entry["suggestion_outcome"] = suggestion_outcome
                if suggestion_points is not None:
                    entry["suggestion_point_outcomes"] = suggestion_points
            if not entry.get("width") or not entry.get("height"):
                if old_file is not None:
                    size = image_dimensions(old_file)
                    if size is not None:
                        entry["width"], entry["height"] = size
            if prompt_chars:
                entry["prompt_chars"] = prompt_chars
            else:
                entry.pop("prompt_chars", None)
            if photo_start and photo_start > 0:
                entry["photo_start"] = int(photo_start)
            updated_entry = entry
            updated_lines.append(json.dumps(entry, ensure_ascii=False))
        else:
            updated_lines.append(line)
    if updated_entry is None:
        return None
    tmp = path.with_name(".index.jsonl.tmp")
    tmp.write_text(
        "\n".join(updated_lines) + ("\n" if updated_lines else ""),
        encoding="utf-8",
    )
    os.chmod(tmp, 0o600)
    tmp.replace(path)
    new_label = str(updated_entry.get("label", ""))
    if old_file is not None and new_label and new_label != old_label:
        target = directory / f"{new_label}_{sha[:12]}.png"
        if old_file != target and old_file.is_file():
            old_file.rename(target)
    return updated_entry
