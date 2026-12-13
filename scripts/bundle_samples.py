"""Bundle the local vpngui sample stores into datasets/ (sanitized).

    uv run --no-dev python -m scripts.bundle_samples
    uv run --no-dev python -m scripts.bundle_samples --provider vone

Gateway URLs/IPs, profile names and cgid values are removed so the result can
be committed to a public repository. Images are copied next to a fresh
index.jsonl in the same layout as ~/.config/vpngui/captcha-samples/<provider>/.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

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
        for entry in load_index(source, provider):
            record = {k: v for k, v in entry.items() if k not in DROP}
            record["kind"] = record.get("kind") or (
                "text" if provider == "vone" else "click"
            )
            image = Path(entry.get("_file") or "")
            if not image.is_file():
                continue
            shutil.copy2(image, out / image.name)
            lines.append(json.dumps(record, ensure_ascii=False))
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
