"""标注器的路径、配置档案和少量持久化状态。"""

from __future__ import annotations

import json
import os
from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".gif", ".webp"}
CALIBRATION_NAME = "calibration.json"


def app_config_dir() -> Path:
    if dirname := os.environ.get("VPNGUI_CONFIG_DIR", "").strip():
        return Path(dirname)
    return Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "vpngui"


def default_inbox(provider: str = "atrust") -> Path:
    return app_config_dir() / "captcha-inbox" / (provider or "atrust")


def default_samples() -> Path:
    return app_config_dir() / "captcha-samples"


def default_webui() -> Path:
    return Path(__file__).resolve().parent.parent / "webui" / "dist"


def calibration_path() -> Path:
    return Path(__file__).resolve().parent.parent / CALIBRATION_NAME


def load_paused(inbox: Path) -> bool:
    """读取每个收件箱持久化的“停止获取”状态。"""
    try:
        payload = json.loads((inbox / "paused.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return bool(payload.get("paused"))


def save_paused(inbox: Path, paused: bool) -> None:
    inbox.mkdir(parents=True, exist_ok=True)
    path = inbox / "paused.json"
    tmp = path.with_name(".paused.tmp")
    tmp.write_text(json.dumps({"paused": bool(paused)}), encoding="utf-8")
    os.chmod(tmp, 0o600)
    tmp.replace(path)


def inbox_images(inbox: Path) -> list[Path]:
    if not inbox.is_dir():
        return []
    images = [
        p for p in inbox.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    ]
    return sorted(images)


def fetch_records(inbox: Path) -> dict[str, dict]:
    records: dict[str, dict] = {}
    try:
        with (inbox / "index.jsonl").open("r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if record.get("file"):
                    records[record["file"]] = record
    except OSError:
        pass
    return records


def gateway_index(inbox: Path) -> dict[str, str]:
    return {
        name: record.get("gateway", "") for name, record in fetch_records(inbox).items()
    }


def load_fetch_state(inbox: Path) -> dict:
    try:
        return json.loads((inbox / "fetch-state.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def save_fetch_state(inbox: Path, state: dict) -> None:
    path = inbox / "fetch-state.json"
    tmp = path.with_name(".fetch-state.tmp")
    tmp.write_text(json.dumps(state), encoding="utf-8")
    os.chmod(tmp, 0o600)
    tmp.replace(path)


def load_profile(ref: str, config_dir: Path) -> tuple[str, object]:
    """将 vpngui 配置档案解析为 (gateway, requests verify 参数)。"""
    raw = json.loads((config_dir / "profiles.json").read_text(encoding="utf-8"))
    items = raw if isinstance(raw, list) else raw.get("profiles", raw)
    if isinstance(items, dict):
        items = list(items.values())
    for profile in items:
        if ref not in (profile.get("id"), profile.get("name")):
            continue
        gateway = profile.get("gateway", "")
        fields = profile.get("fields") or {}
        if str(fields.get("insecure", "")).lower() in ("1", "true", "yes"):
            verify = False
        elif fields.get("ca_file"):
            verify = fields["ca_file"]
        else:
            verify = True
        return gateway, verify
    raise SystemExit(f"profile not found: {ref}")


def image_suffix(data: bytes) -> str | None:
    if data[:3] == b"\xff\xd8\xff":
        return "jpg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    return None
