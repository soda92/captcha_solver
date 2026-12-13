"""Local labeling server for fetched CAPTCHA images.

The UI is a Vite/Svelte app in ``clickcaptcha/webui``; build it once with::

    pnpm --dir clickcaptcha/webui install
    pnpm --dir clickcaptcha/webui build

Then run::

    uv run --extra click python -m clickcaptcha.labeler --profile 玉桥VPN-1 --open

The server binds to 127.0.0.1, fetches images on demand (anonymous authConfig +
checkCode only), and stores labels directly in the vpngui captchasamples
layout so the GUI and ``scripts/captcha/export_click.py`` share one dataset.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib3
import webbrowser
from pathlib import Path

import requests
from flask import Flask, Response, jsonify, request, send_from_directory
from PIL import Image

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".gif", ".webp"}
CALIBRATION_NAME = "calibration.json"
EVAL_TOLERANCE = 15.0
# The gateway's anonymous sid expires after a couple of minutes; refresh well
# before that and retry once if a request still comes back as "会话无效".
SESSION_TTL = 60.0
FAILURE_BACKOFF = 30.0


# ---------------------------------------------------------------- filesystem


def app_config_dir() -> Path:
    if dirname := os.environ.get("VPNGUI_CONFIG_DIR", "").strip():
        return Path(dirname)
    return Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "vpngui"


def default_inbox() -> Path:
    return app_config_dir() / "captcha-inbox" / "atrust"


def default_samples() -> Path:
    return app_config_dir() / "captcha-samples"


def default_webui() -> Path:
    return Path(__file__).resolve().parent / "webui" / "dist"


def calibration_path() -> Path:
    return Path(__file__).resolve().parent / CALIBRATION_NAME


def inbox_images(inbox: Path) -> list[Path]:
    if not inbox.is_dir():
        return []
    images = [
        p
        for p in inbox.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    ]
    return sorted(images)


def gateway_index(inbox: Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    try:
        with (inbox / "index.jsonl").open("r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if record.get("file"):
                    mapping[record["file"]] = record.get("gateway", "")
    except OSError:
        pass
    return mapping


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
    """Resolve a vpngui profile to (gateway, requests verify argument)."""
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


# ---------------------------------------------------------------- labels/index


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


def stats(samples_root: Path, provider: str, inbox: Path, fetcher, prefetch: int) -> dict:
    entries = load_index(samples_root, provider)
    click = sum(1 for e in entries if (e.get("kind") or "click") == "click")
    text = sum(1 for e in entries if e.get("kind") == "text")
    state = load_fetch_state(inbox)
    calibration = load_calibration()
    return {
        "queue": len(inbox_images(inbox)),
        "labeled_click": click,
        "labeled_text": text,
        "fetch": {
            "date": state.get("date", ""),
            "count": int(state.get("count", 0)),
            "max": fetcher.max_per_day if fetcher else 0,
        },
        "interval": fetcher.interval if fetcher else 0,
        "prefetch": prefetch,
        "calibration": calibration,
    }


def load_calibration() -> dict | None:
    try:
        return json.loads(calibration_path().read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def save_calibration(payload: dict) -> None:
    path = calibration_path()
    tmp = path.with_name(".calibration.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.chmod(tmp, 0o600)
    tmp.replace(path)


# ------------------------------------------------------------ eval/calibrate


def compare_points(
    expected: list[list[int]], predicted: list[list[int]], tolerance: float = EVAL_TOLERANCE
) -> dict:
    """Per-point distances and whether the prediction is acceptable."""
    if len(expected) != len(predicted):
        return {"errors": [], "exact": False}
    errors = [round(math.dist(p, q), 1) for p, q in zip(predicted, expected)]
    return {"errors": errors, "exact": bool(errors) and all(e <= tolerance for e in errors)}


def _load_solver():
    """Import the OpenCV solver lazily so labeling works without the extra."""
    from clickcaptcha.solver import solve_image

    return solve_image


def export_click_dataset(samples_root: Path, provider: str, dest: Path) -> int:
    """Write an evaluator dataset (images/ + labels.jsonl); returns sample count."""
    entries = [
        e
        for e in load_index(samples_root, provider)
        if (e.get("kind") or "click") == "click" and e.get("points") and e.get("_file")
    ]
    images = dest / "images"
    images.mkdir(parents=True, exist_ok=True)
    lines = []
    for index, entry in enumerate(entries):
        source = Path(entry["_file"])
        target = images / f"{provider}__{index:04d}{source.suffix or '.png'}"
        shutil.copyfile(source, target)
        lines.append(
            json.dumps(
                {
                    "image": str(target.relative_to(dest)),
                    "points": entry.get("points") or [],
                    "width": entry.get("width") or 0,
                    "height": entry.get("height") or 0,
                    "kind": "click",
                    "provider": entry.get("provider") or provider,
                    "gateway": entry.get("gateway", ""),
                    "profile": entry.get("profile", ""),
                    "rejected": False,
                },
                ensure_ascii=False,
            )
        )
    (dest / "labels.jsonl").write_text("\n".join(lines) + ("\n" if lines else ""))
    return len(entries)


def run_evaluation(samples_root: Path, provider: str) -> str:
    with tempfile.TemporaryDirectory(prefix="click-eval-") as tmp:
        count = export_click_dataset(samples_root, provider, Path(tmp))
        if count == 0:
            raise ValueError("no confirmed click samples to evaluate")
        result = subprocess.run(
            [sys.executable, "-m", "click.evaluate", "--dataset", tmp],
            cwd=str(Path(__file__).resolve().parent.parent),
            capture_output=True,
            text=True,
            timeout=900,
        )
        output = (result.stdout or "") + (result.stderr or "")
        if result.returncode != 0:
            raise RuntimeError(output.strip() or f"evaluate exited {result.returncode}")
        return output.strip()


def calibrate(samples_root: Path, provider: str) -> dict:
    from clickcaptcha.solver import solve_image  # needs the optional cv2 extra

    entries = [
        e
        for e in load_index(samples_root, provider)
        if (e.get("kind") or "click") == "click" and e.get("points") and e.get("_file")
    ]
    if not entries:
        raise ValueError("no confirmed click samples to calibrate on")

    results: list[tuple[float, bool]] = []
    for entry in entries:
        try:
            payload = solve_image(Path(entry["_file"]))
        except Exception:  # noqa: BLE001 - a broken sample must not abort calibration
            results.append((0.0, False))
            continue
        comparison = compare_points(entry["points"], payload["coordinates"])
        results.append((float(payload["confidence"]), comparison["exact"]))

    lines = [f"calibration samples: {len(results)}", ""]
    table = []
    best = None
    for step in range(0, 20):
        threshold = step / 20
        accepted = [ok for confidence, ok in results if confidence >= threshold]
        coverage = len(accepted) / len(results)
        precision = (sum(accepted) / len(accepted)) if accepted else 0.0
        score = precision * coverage
        table.append(
            {"threshold": round(threshold, 2), "coverage": round(coverage, 3), "precision": round(precision, 3)}
        )
        lines.append(
            f"threshold {threshold:.2f}: coverage {coverage:.0%}, precision {precision:.0%}"
        )
        if best is None or score > best["score"]:
            best = {
                "score": score,
                "threshold": round(threshold, 2),
                "coverage": round(coverage, 3),
                "precision": round(precision, 3),
            }
    calibration = {
        "threshold": best["threshold"] if best else 0.0,
        "coverage": best["coverage"] if best else 0.0,
        "precision": best["precision"] if best else 0.0,
        "samples": len(results),
        "tolerance_px": EVAL_TOLERANCE,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    save_calibration(calibration)
    lines.append("")
    lines.append(
        f"chosen threshold {calibration['threshold']:.2f} "
        f"(coverage {calibration['coverage']:.0%}, precision {calibration['precision']:.0%})"
    )
    return {"calibration": calibration, "output": "\n".join(lines), "table": table}


# ------------------------------------------------------------------- fetching


class Fetcher:
    """Fetch one CAPTCHA image on demand, with a cooldown and a daily cap.

    Only the anonymous authConfig + checkCode endpoints are used: no password
    is sent, so this cannot lock an account or count as a login attempt.
    """

    def __init__(
        self,
        gateway: str,
        verify,
        inbox: Path,
        interval: float,
        jitter: float,
        max_per_day: int,
        logf,
        session_factory=None,
    ):
        self.gateway = gateway.rstrip("/")
        self.verify = verify
        self.inbox = inbox
        self.interval = max(5.0, float(interval))
        self.jitter = max(0.0, float(jitter))
        self.max_per_day = max(0, int(max_per_day))
        self.logf = logf
        self._session_factory = session_factory or requests.Session
        self._lock = threading.Lock()
        self._session = None
        self._session_at = 0.0
        self._backoff_until = 0.0
        self._last = 0.0

    def retry_after(self) -> float:
        state = load_fetch_state(self.inbox)
        if self._last <= 0:
            self._last = float(state.get("last_unix", 0) or 0)
        remaining = self.interval - (time.time() - self._last)
        return max(0.0, remaining, self._backoff_until - time.time())

    def _open_session(self) -> None:
        session = self._session_factory()
        session.headers["User-Agent"] = "vpngui-captcha-labeler/1.0"
        config = session.get(
            self.gateway + "/passport/v1/public/authConfig",
            verify=self.verify,
            timeout=15,
        )
        config.raise_for_status()
        self._session = session
        self._session_at = time.time()
        self.logf(f"anonymous session established with {self.gateway}")

    def _ensure_session(self, force: bool = False) -> None:
        if force or self._session is None or time.time() - self._session_at > SESSION_TTL:
            self._open_session()

    def _check_code(self) -> bytes:
        response = self._session.get(
            self.gateway + "/passport/v1/public/checkCode",
            params={"rnd": str(int(time.time() * 1000))},
            verify=self.verify,
            timeout=15,
        )
        response.raise_for_status()
        return response.content

    @staticmethod
    def _session_error(data: bytes) -> str:
        try:
            payload = json.loads(data)
        except (ValueError, TypeError):
            return ""
        if payload.get("code"):
            return f"{payload.get('message', 'error')} (code {payload.get('code')})"
        return ""

    def daily_allowed(self) -> bool:
        state = load_fetch_state(self.inbox)
        today = time.strftime("%Y-%m-%d")
        if state.get("date") != today:
            return True
        if self.max_per_day <= 0:
            return True
        return int(state.get("count", 0)) < self.max_per_day

    def fetch(self) -> Path | None:
        with self._lock:
            if self.retry_after() > 0 or not self.daily_allowed():
                return None
            self._ensure_session()
            data = self._check_code()
            suffix = image_suffix(data)
            if not suffix:
                # The sid can expire between the TTL check and this request.
                self.logf("gateway rejected the session; re-authenticating")
                self._ensure_session(force=True)
                data = self._check_code()
                suffix = image_suffix(data)
            if not suffix:
                self._backoff_until = time.time() + FAILURE_BACKOFF
                reason = self._session_error(data)
                snippet = data[:120].decode("utf-8", "replace").replace("\n", " ")
                raise RuntimeError(
                    f"gateway did not return an image: {reason or snippet}"
                )
            self._backoff_until = 0.0

            digest = hashlib.sha256(data).hexdigest()
            name = f"{int(time.time())}-{digest[:12]}.{suffix}"
            path = self.inbox / name
            path.write_bytes(data)
            os.chmod(path, 0o600)
            record = {
                "file": name,
                "sha256": digest,
                "gateway": self.gateway,
                "bytes": len(data),
                "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            }
            with (self.inbox / "index.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            os.chmod(self.inbox / "index.jsonl", 0o600)

            state = load_fetch_state(self.inbox)
            today = time.strftime("%Y-%m-%d")
            if state.get("date") != today:
                state = {"date": today, "count": 0}
            state["count"] = int(state.get("count", 0)) + 1
            state["last_unix"] = int(time.time())
            save_fetch_state(self.inbox, state)
            self._last = time.time()
            self.logf(f"fetched {name} ({len(data)} bytes, {state['count']} today)")
            return path


# --------------------------------------------------------------------- server


def create_app(
    *,
    inbox: Path,
    sample_root: Path,
    provider: str,
    mode: str,
    webui: Path,
    fetcher: Fetcher | None = None,
    prefetch: int = 4,
):
    app = Flask(__name__)
    app.json.ensure_ascii = False
    work_lock = threading.Lock()
    prediction_lock = threading.Lock()
    predictions: dict[str, dict] = {}
    webui_root = webui.resolve()

    def fail(status: int, message: str):
        response = jsonify({"error": message})
        response.status_code = status
        return response

    def label_action(kind: str, payload: dict):
        name = str(payload.get("name", ""))
        if not name or "/" in name or "\\" in name or name.startswith("."):
            return fail(400, "invalid file name")
        image_path = inbox / name
        if not image_path.is_file():
            return fail(404, "image not found (already labeled?)")
        gateway = gateway_index(inbox).get(name, "")
        try:
            if kind == "skip":
                skipped = inbox / "skipped"
                skipped.mkdir(exist_ok=True)
                shutil.move(str(image_path), str(skipped / name))
                return jsonify({"remaining": len(inbox_images(inbox))})
            if kind == "save":
                points = payload.get("points") or []
                if not isinstance(points, list) or not 1 <= len(points) <= 10:
                    return fail(400, "expected 1..10 points")
                saved = save_sample(
                    sample_root=sample_root,
                    provider=provider,
                    image_path=image_path,
                    gateway=gateway,
                    kind="click",
                    points=points,
                    mode="click",
                )
            else:
                saved = save_sample(
                    sample_root=sample_root,
                    provider=provider,
                    image_path=image_path,
                    gateway=gateway,
                    kind="text",
                    code=str(payload.get("code", "")),
                    mode="text",
                )
        except Exception as exc:  # noqa: BLE001 - storage boundary
            return fail(500, str(exc))
        return jsonify(
            {
                "saved": str(saved) if saved else "duplicate",
                "remaining": len(inbox_images(inbox)),
            }
        )

    def review_action(kind: str, payload: dict):
        sha = str(payload.get("sha", ""))
        entries = load_index(sample_root, provider)
        entry = next((e for e in entries if str(e.get("image_sha256")) == sha), None)
        if not entry or not entry.get("_file"):
            return fail(404, "sample not found")
        source = Path(entry["_file"])
        try:
            if kind == "delete":
                source.unlink()
            else:
                data = source.read_bytes()
                suffix = image_suffix(data) or source.suffix.lstrip(".") or "png"
                target = inbox / f"relabel-{sha[:12]}.{suffix}"
                shutil.move(str(source), str(target))
            rewrite_index(sample_root, provider, sha)
        except OSError as exc:
            return fail(500, str(exc))
        return jsonify({"ok": True, "remaining": len(inbox_images(inbox))})

    @app.get("/api/state")
    def api_state():
        return jsonify({"mode": mode, "remaining": len(inbox_images(inbox))})

    @app.get("/api/stats")
    def api_stats():
        return jsonify(stats(sample_root, provider, inbox, fetcher, prefetch))

    @app.get("/api/calibration")
    def api_calibration():
        return jsonify({"calibration": load_calibration()})

    @app.get("/api/labeled/list")
    def api_labeled_list():
        entries = [
            {k: v for k, v in entry.items() if not k.startswith("_")}
            for entry in load_index(sample_root, provider)
        ]
        return jsonify({"entries": entries})

    @app.get("/api/labeled/image")
    def api_labeled_image():
        sha = request.args.get("sha", "")
        entries = load_index(sample_root, provider)
        entry = next((e for e in entries if str(e.get("image_sha256")) == sha), None)
        if not entry or not entry.get("_file"):
            return fail(404, "sample not found")
        data = Path(entry["_file"]).read_bytes()
        content_type = "image/jpeg" if image_suffix(data) == "jpg" else "image/png"
        return Response(data, mimetype=content_type)

    @app.get("/api/next")
    def api_next():
        images = inbox_images(inbox)
        retry_after = 0.0
        if len(images) < prefetch and fetcher is not None:
            retry_after = fetcher.retry_after()
            if retry_after <= 0:
                if fetcher.daily_allowed():
                    try:
                        fetcher.fetch()
                    except Exception as exc:  # noqa: BLE001 - gateway/network
                        app.logger.warning("fetch failed: %s", exc)
                        return jsonify(
                            {"remaining": 0, "retry_after": 60, "error": str(exc)}
                        )
                else:
                    return jsonify({"remaining": 0, "daily_cap": True})
            images = inbox_images(inbox)
        if not images:
            return jsonify({"remaining": 0, "retry_after": math.ceil(retry_after)})
        path = images[0]
        try:
            with Image.open(path) as image:
                width, height = image.size
            data = path.read_bytes()
        except Exception as exc:  # noqa: BLE001 - corrupt fetch
            path.rename(path.with_suffix(path.suffix + ".bad"))
            return fail(500, f"cannot read {path.name}: {exc}")
        suffix = "jpeg" if path.suffix.lower() in (".jpg", ".jpeg") else path.suffix.lstrip(".")
        return jsonify(
            {
                "name": path.name,
                "image": f"data:image/{suffix};base64," + base64.b64encode(data).decode(),
                "width": width,
                "height": height,
                "remaining": len(images),
            }
        )

    @app.post("/api/save")
    def api_save():
        return label_action("save", request.get_json(silent=True) or {})

    @app.post("/api/text")
    def api_text():
        return label_action("text", request.get_json(silent=True) or {})

    @app.post("/api/skip")
    def api_skip():
        return label_action("skip", request.get_json(silent=True) or {})

    @app.post("/api/labeled/delete")
    def api_delete():
        payload = request.get_json(silent=True) or {}
        predictions.pop(str(payload.get("sha", "")), None)
        return review_action("delete", payload)

    @app.post("/api/labeled/relabel")
    def api_relabel():
        payload = request.get_json(silent=True) or {}
        predictions.pop(str(payload.get("sha", "")), None)
        return review_action("relabel", payload)

    @app.post("/api/labeled/predict")
    def api_predict():
        payload = request.get_json(silent=True) or {}
        sha = str(payload.get("sha", ""))
        if not sha:
            return fail(400, "sha is required")
        with prediction_lock:
            if sha in predictions:
                return jsonify(predictions[sha])
            entries = load_index(sample_root, provider)
            entry = next(
                (e for e in entries if str(e.get("image_sha256")) == sha), None
            )
            if not entry or not entry.get("_file"):
                return fail(404, "sample not found")
            if (entry.get("kind") or "click") != "click":
                return fail(400, "only click samples can be predicted")
            try:
                solve = _load_solver()
            except ImportError:
                return fail(503, "solver extra not installed (uv sync --extra click)")
            try:
                result = solve(Path(entry["_file"]))
            except Exception as exc:  # noqa: BLE001 - solver boundary
                return fail(500, str(exc))
            comparison = compare_points(
                entry.get("points") or [], result.get("coordinates") or []
            )
            prediction = {
                "coordinates": result.get("coordinates") or [],
                "confidence": result.get("confidence", 0.0),
                "details": result.get("details") or [],
                "errors": comparison["errors"],
                "exact": comparison["exact"],
                "tolerance": EVAL_TOLERANCE,
            }
            predictions[sha] = prediction
            return jsonify(prediction)

    @app.post("/api/eval")
    def api_eval():
        if not work_lock.acquire(blocking=False):
            return fail(409, "another evaluation/calibration is running")
        try:
            return jsonify({"output": run_evaluation(sample_root, provider)})
        except Exception as exc:  # noqa: BLE001 - CLI boundary
            return fail(500, str(exc))
        finally:
            work_lock.release()

    @app.post("/api/calibrate")
    def api_calibrate():
        if not work_lock.acquire(blocking=False):
            return fail(409, "another evaluation/calibration is running")
        try:
            return jsonify(calibrate(sample_root, provider))
        except Exception as exc:  # noqa: BLE001 - CLI boundary
            return fail(500, str(exc))
        finally:
            work_lock.release()

    @app.get("/")
    def index():
        return send_from_directory(webui, "index.html")

    @app.get("/<path:asset>")
    def spa(asset: str):
        if asset.startswith("api/"):
            return fail(404, "not found")
        candidate = (webui / asset).resolve()
        try:
            candidate.relative_to(webui_root)
        except ValueError:
            return fail(403, "forbidden")
        if candidate.is_file():
            return send_from_directory(webui, asset)
        return send_from_directory(webui, "index.html")

    return app


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--inbox", type=Path, default=default_inbox())
    parser.add_argument("--samples", type=Path, default=default_samples())
    parser.add_argument("--provider", default="atrust")
    parser.add_argument("--mode", choices=["click", "text"], default="click")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="open the browser")
    parser.add_argument("--webui-dir", type=Path, default=default_webui())
    parser.add_argument("--profile", help="vpngui profile (id or name) to fetch with")
    parser.add_argument("--gateway", help="gateway URL to fetch with (instead of --profile)")
    parser.add_argument("--insecure", action="store_true", help="skip TLS verification")
    parser.add_argument("--ca-file", help="CA bundle (PEM)")
    parser.add_argument(
        "--fetch-interval",
        type=float,
        default=10.0,
        help="minimum seconds between fetches (default: %(default)s)",
    )
    parser.add_argument(
        "--fetch-jitter",
        type=float,
        default=3.0,
        help="random extra delay in seconds (default: %(default)s)",
    )
    parser.add_argument(
        "--max-per-day",
        type=int,
        default=200,
        help="daily fetch cap (0 = unlimited, default: %(default)s)",
    )
    parser.add_argument(
        "--prefetch",
        type=int,
        default=4,
        help="fetch when fewer than N images are queued (default: %(default)s)",
    )
    parser.add_argument(
        "--no-fetch",
        action="store_true",
        help="label existing images only (no gateway access)",
    )
    args = parser.parse_args(argv)

    if not (args.webui_dir / "index.html").is_file():
        print(
            f"labeler: web UI not built at {args.webui_dir}\n"
            "  pnpm --dir clickcaptcha/webui install\n"
            "  pnpm --dir clickcaptcha/webui build",
            file=sys.stderr,
        )
        return 1
    if not args.inbox.is_dir():
        args.inbox.mkdir(parents=True, exist_ok=True)

    fetcher = None
    if not args.no_fetch:
        gateway = args.gateway
        verify: object = False if args.insecure else (args.ca_file or True)
        if not gateway and args.profile:
            gateway, profile_verify = load_profile(args.profile, app_config_dir())
            if not args.insecure and not args.ca_file:
                verify = profile_verify
        if gateway:
            fetcher = Fetcher(
                gateway=gateway,
                verify=verify,
                inbox=args.inbox,
                interval=args.fetch_interval,
                jitter=args.fetch_jitter,
                max_per_day=args.max_per_day,
                logf=lambda message: print(f"labeler: {message}", file=sys.stderr),
            )
        else:
            print(
                "labeler: no --profile/--gateway, existing images only",
                file=sys.stderr,
            )

    app = create_app(
        inbox=args.inbox,
        sample_root=args.samples,
        provider=args.provider,
        mode=args.mode,
        webui=args.webui_dir,
        fetcher=fetcher,
        prefetch=max(1, args.prefetch),
    )
    url = f"http://127.0.0.1:{args.port}/"
    print(f"labeler: {len(inbox_images(args.inbox))} image(s) in {args.inbox}")
    print(f"labeler: {url} (Ctrl+C to stop)")
    if args.open:
        webbrowser.open(url)
    app.run(host="127.0.0.1", port=args.port, threaded=True, use_reloader=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
