"""Sample store: labels, index.jsonl handling and saving."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

from PIL import Image


def label_from_points(points: list[list[int]]) -> str:
    """Filename-safe label, mirroring pkg/captchasamples clickLabel."""
    parts = []
    for x, y in points:
        parts.append(f"x{int(x)}y{int(y)}")
        if sum(len(p) for p in parts) >= 40:
            break
    return "".join(parts)


def sanitize_code(code: str) -> str:
    return "".join(ch for ch in code.strip() if ch.isalnum())[:12]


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
                entry["_file"] = str(
                    resolve_sample_image(samples_root, provider, entry) or ""
                )
                entries.append(entry)
    except OSError:
        return []
    return entries


def resolve_sample_image(
    samples_root: Path, provider: str, entry: dict
) -> Path | None:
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
) -> Path | None:
    """Store one labeled sample in the vpngui captchasamples layout."""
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


