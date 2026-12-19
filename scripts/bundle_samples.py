"""将本地 vpngui 样本存储打包到 datasets/（已脱敏）。

    uv run --no-dev python -m scripts.bundle_samples
    uv run --no-dev python -m scripts.bundle_samples --provider vone

网关 URL/IP、配置名称和 cgid 值会被移除，以便结果可以
提交到公开仓库。图片会复制到全新的 index.jsonl 旁边，
目录布局与 ~/.config/vpngui/captcha-samples/<provider>/ 相同。
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from clickcaptcha.labeler.box_suggestions import evaluate_saved_click_suggestion
from clickcaptcha.labeler.store import load_index

DROP = {"_file", "gateway", "profile", "cgid"}


def bundle(source: Path, dest: Path, providers: list[str]) -> None:
    for provider in providers:
        if not (source / provider).is_dir():
            print(f"skip {provider}: {source / provider} not found")
            continue
        out = dest / provider
        out.mkdir(parents=True, exist_ok=True)
        lines = []
        kept_images: set[str] = set()
        for entry in load_index(source, provider):
            record = {k: v for k, v in entry.items() if k not in DROP}
            record["kind"] = record.get("kind") or (
                "text" if provider == "vone" else "click"
            )
            if record["kind"] == "click":
                outcome, outcomes = evaluate_saved_click_suggestion(record)
                if outcome is not None:
                    record["suggestion_outcome"] = outcome
                if outcomes is not None:
                    record["suggestion_point_outcomes"] = outcomes
            image = Path(entry.get("_file") or "")
            if not image.is_file():
                continue
            shutil.copy2(image, out / image.name)
            kept_images.add(image.name)
            lines.append(json.dumps(record, ensure_ascii=False))
        # 删除因改标/删样本留下的孤立图片，保持快照与 index.jsonl 一致。
        for existing in out.iterdir():
            if (
                existing.is_file()
                and existing.suffix.lower() in {".png", ".jpg", ".jpeg"}
                and existing.name not in kept_images
            ):
                existing.unlink()
        (out / "index.jsonl").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
        )
        print(f"{provider}: {len(lines)} samples -> {out}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=Path.home() / ".config" / "vpngui" / "captcha-samples",
    )
    parser.add_argument("--dest", type=Path, default=Path("datasets"))
    parser.add_argument(
        "--provider",
        action="append",
        help="provider to bundle (repeatable; default: vone and atrust)",
    )
    args = parser.parse_args()
    bundle(args.source, args.dest, args.provider or ["vone", "atrust"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
