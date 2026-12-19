"""点击样本 YOLO 场景框、提示/目标裁剪图与元数据导出。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .boxes import (
    boxes_from_proposal,
    normalize_boxes,
    normalize_prompt_chars,
    propose_boxes,
)
from .geometry import dedupe_glyph_boxes
from .store import load_index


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
    min_glyphs: int = 0,
    max_glyphs: int = 0,
    clean_background: bool = False,
    background_model_path: Path | str | None = None,
) -> dict:
    """导出 YOLO 场景框 + 提示/目标裁剪图 + pairs.jsonl。

    设置 ``reviewed_only=True`` 时，只导出其存储的所有框都已标记为已审核的样本，
    用于干净数据消融实验和最终训练。
    """
    from PIL import Image

    bg_model = None
    if clean_background:
        from .. import backgrounds

        if background_model_path:
            bg_model = backgrounds.load_background_model(
                Path(background_model_path)
            )
        else:
            bg_model = backgrounds.load_default_background_model()
        if bg_model is None:
            raise RuntimeError(
                "no background model; run python -m clickcaptcha.backgrounds build"
            )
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
        "min_glyphs": min_glyphs,
        "max_glyphs": max_glyphs,
        "clean_background": clean_background,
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
        boxes = dedupe_glyph_boxes(
            normalize_boxes(boxes, width, height), points=entry.get("points") or []
        )
        if not boxes:
            summary["skipped"] += 1
            continue
        glyph_count = sum(1 for box in boxes if box["role"] == "glyph")
        if (min_glyphs and glyph_count < min_glyphs) or (
            max_glyphs and glyph_count > max_glyphs
        ):
            summary["skipped"] += 1
            continue
        if not photo_start:
            prompt_y = [b["box"][1] for b in boxes if b["role"] == "prompt"]
            photo_start = min(prompt_y) if prompt_y else height
        scene_height = max(1, min(height, photo_start))
        if bg_model is not None:
            import cv2
            import numpy as np

            from .. import backgrounds

            full_bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
            cleaned_bgr, _ = backgrounds.clean_image(full_bgr, bg_model)
            cleaned_rgb = cv2.cvtColor(cleaned_bgr, cv2.COLOR_BGR2RGB)
            scene = Image.fromarray(cleaned_rgb[:scene_height])
        else:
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
