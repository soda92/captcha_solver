"""Local labeling UI for fetched CAPTCHA images.

Fetch images slowly with ``vpnc captcha-samples fetch`` (no login attempts), then
label them here. Saves directly into the vpngui sample store layout, so
``scripts/captcha/export_click.py`` and the GUI sampler share the dataset.

    vpnc captcha-samples fetch --profile 玉桥VPN-1 --count 5 --interval 30s
    uv run --extra click python -m click.labeler --mode click

The server binds to 127.0.0.1 and is unauthenticated: only run it while you are
actively labeling.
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
import ssl
import sys
import threading
import time
import urllib3
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import requests
from PIL import Image

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".gif", ".webp"}

INDEX_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CAPTCHA labeler</title>
<style>
  :root { color-scheme: light dark; }
  body { margin: 0; font-family: -apple-system, "Segoe UI", Roboto, sans-serif;
         background: #14161a; color: #e6e8eb; }
  header { display: flex; align-items: center; gap: 16px; padding: 12px 18px;
           border-bottom: 1px solid #2a2f36; }
  header h1 { font-size: 16px; margin: 0; font-weight: 600; }
  header .count { color: #8b95a5; font-size: 13px; }
  main { padding: 18px; max-width: 900px; margin: 0 auto; }
  .hint { color: #9aa4b2; font-size: 13px; margin: 0 0 12px; }
  .stage { position: relative; display: inline-block; cursor: crosshair;
           user-select: none; background: #fff; border-radius: 6px; }
  .stage img { display: block; border-radius: 6px; }
  .marker { position: absolute; width: 26px; height: 26px; margin: -13px 0 0 -13px;
            border-radius: 50%; background: rgba(24,144,255,.85); color: #fff;
            font: 700 13px/26px sans-serif; text-align: center; pointer-events: none;
            box-shadow: 0 1px 4px rgba(0,0,0,.4); }
  .toolbar { display: flex; align-items: center; gap: 8px; margin: 12px 0; flex-wrap: wrap; }
  button { padding: 7px 14px; border-radius: 6px; border: 1px solid #3a414b;
           background: #232830; color: #e6e8eb; font-size: 14px; cursor: pointer; }
  button.primary { background: #2f6feb; border-color: #2f6feb; }
  button:disabled { opacity: .45; cursor: not-allowed; }
  input[type=text] { padding: 8px 10px; border-radius: 6px; border: 1px solid #3a414b;
                     background: #232830; color: #e6e8eb; font-size: 15px; width: 220px; }
  .status { color: #9aa4b2; font-size: 13px; margin-left: auto; }
  .msg { margin-top: 10px; font-size: 13px; color: #ffb454; min-height: 18px; }
  .empty { color: #9aa4b2; padding: 40px 0; }
</style>
</head>
<body>
<header>
  <h1>CAPTCHA labeler</h1>
  <span class="count" id="count"></span>
</header>
<main>
  <p class="hint" id="hint"></p>
  <div id="empty" class="empty" hidden>
    No unlabeled images left. Fetch more with
    <code>vpnc captcha-samples fetch --profile … --count 5 --interval 30s</code>.
  </div>
  <div id="content">
    <div class="stage" id="stage"><img id="img" alt="captcha" draggable="false"></div>
    <div class="toolbar" id="clickTools">
      <button id="undo">Undo</button>
      <button id="clear">Clear</button>
      <button class="primary" id="save">Save</button>
      <button id="skip">Skip</button>
      <span class="status" id="selected">0 points</span>
    </div>
    <div class="toolbar" id="textTools" hidden>
      <input type="text" id="code" placeholder="captcha code" autocomplete="off">
      <button class="primary" id="saveText">Save</button>
      <button id="skipText">Skip</button>
    </div>
  </div>
  <div class="msg" id="msg"></div>
</main>
<script>
let mode = "click";
let current = null;
let points = [];
let natural = {w: 0, h: 0};
const $ = (id) => document.getElementById(id);

function setStatus(n, total) {
  $("count").textContent = total === null ? "" : `${total} image(s) left`;
  $("selected").textContent = `${n} point${n === 1 ? "" : "s"}`;
}

async function api(path, body) {
  const res = await fetch(path, body === undefined ? {} : {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(body),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || res.statusText);
  return data;
}

async function loadNext() {
  points = [];
  $("msg").textContent = "";
  $("hint").textContent = "Fetching the next image…";
  const data = await api("/api/next");
  if (!data.image) {
    current = null;
    $("content").hidden = true;
    $("empty").hidden = false;
    if (data.daily_cap) {
      $("hint").textContent =
        "Daily fetch cap reached. Resume tomorrow or raise --max-per-day.";
    } else if (data.error) {
      $("hint").textContent =
        `Fetch failed: ${data.error} — retrying in ${data.retry_after || 60}s`;
      setTimeout(loadNext, Math.min(data.retry_after || 60, 30) * 1000);
    } else if (data.retry_after) {
      $("hint").textContent =
        `Waiting for the gateway cooldown (${data.retry_after}s)…`;
      setTimeout(loadNext, Math.min(data.retry_after, 15) * 1000);
    } else {
      $("hint").textContent = "No unlabeled images left.";
    }
    setStatus(0, 0);
    return;
  }
  current = data;
  natural = {w: data.width, h: data.height};
  const img = $("img");
  img.src = data.image;
  img.style.width = data.width * 2 + "px";
  img.onload = () => {
    img.style.width = Math.min(data.width * 2, 860) + "px";
    render();
  };
  $("hint").textContent = mode === "click"
    ? 'Click the characters in the order shown at the bottom of the image.'
    : "Type the code shown in the image.";
  $("empty").hidden = true;
  $("content").hidden = false;
  setStatus(0, data.remaining);
}

function render() {
  document.querySelectorAll(".marker").forEach((m) => m.remove());
  const img = $("img");
  const rect = img.getBoundingClientRect();
  points.forEach((p, i) => {
    const m = document.createElement("div");
    m.className = "marker";
    m.textContent = String(i + 1);
    m.style.left = (p[0] / natural.w) * rect.width + "px";
    m.style.top = (p[1] / natural.h) * rect.height + "px";
    $("stage").appendChild(m);
  });
  setStatus(points.length, current ? current.remaining : 0);
}

$("stage").addEventListener("click", (event) => {
  if (!current || mode !== "click") return;
  const rect = $("img").getBoundingClientRect();
  const x = Math.max(0, Math.min(natural.w - 1,
    Math.round(((event.clientX - rect.left) * natural.w) / rect.width)));
  const y = Math.max(0, Math.min(natural.h - 1,
    Math.round(((event.clientY - rect.top) * natural.h) / rect.height)));
  points.push([x, y]);
  render();
});

$("undo").onclick = () => { points.pop(); render(); };
$("clear").onclick = () => { points = []; render(); };
$("save").onclick = savePoints;
$("skip").onclick = skip;
$("saveText").onclick = saveText;
$("skipText").onclick = skip;

async function savePoints() {
  if (!current || points.length === 0) return;
  try {
    await api("/api/save", {name: current.name, points});
    await loadNext();
  } catch (err) { $("msg").textContent = String(err.message || err); }
}

async function saveText() {
  if (!current) return;
  const code = $("code").value.trim();
  if (!code) return;
  try {
    await api("/api/text", {name: current.name, code});
    $("code").value = "";
    await loadNext();
  } catch (err) { $("msg").textContent = String(err.message || err); }
}

async function skip() {
  if (!current) return;
  try { await api("/api/skip", {name: current.name}); await loadNext(); }
  catch (err) { $("msg").textContent = String(err.message || err); }
}

window.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && mode === "click") { event.preventDefault(); savePoints(); }
  if (event.key.toLowerCase() === "s" && event.target.tagName !== "INPUT") {
    event.preventDefault(); skip();
  }
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "z") {
    event.preventDefault(); points.pop(); render();
  }
});

fetch("/api/state").then((r) => r.json()).then((data) => {
  mode = data.mode;
  $("clickTools").hidden = mode !== "click";
  $("textTools").hidden = mode === "click";
  $("stage").style.cursor = mode === "click" ? "crosshair" : "default";
  loadNext();
});
</script>
</body>
</html>
"""


def app_config_dir() -> Path:
    if dirname := os.environ.get("VPNGUI_CONFIG_DIR", "").strip():
        return Path(dirname)
    return Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "vpngui"


def default_inbox() -> Path:
    return app_config_dir() / "captcha-inbox" / "atrust"


def default_samples() -> Path:
    return app_config_dir() / "captcha-samples"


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
    """Map fetched file names to their gateway from the fetcher's index."""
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

    directory = sample_root / provider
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
    # Keep the JPEG bytes; the .png name is the trainer's glob convention.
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
    ):
        self.gateway = gateway.rstrip("/")
        self.verify = verify
        self.inbox = inbox
        self.interval = max(5.0, float(interval))
        self.jitter = max(0.0, float(jitter))
        self.max_per_day = max(0, int(max_per_day))
        self.logf = logf
        self._lock = threading.Lock()
        self._session: requests.Session | None = None
        self._last = 0.0

    def retry_after(self) -> float:
        state = load_fetch_state(self.inbox)
        if self._last <= 0:
            self._last = float(state.get("last_unix", 0) or 0)
        remaining = self.interval - (time.time() - self._last)
        return max(0.0, remaining)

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
            if self._session is None:
                session = requests.Session()
                session.headers["User-Agent"] = "vpngui-captcha-labeler/1.0"
                config = session.get(
                    self.gateway + "/passport/v1/public/authConfig",
                    verify=self.verify,
                    timeout=15,
                )
                config.raise_for_status()
                self._session = session
                self.logf(f"anonymous session established with {self.gateway}")
            response = self._session.get(
                self.gateway + "/passport/v1/public/checkCode",
                params={"rnd": str(int(time.time() * 1000))},
                verify=self.verify,
                timeout=15,
            )
            response.raise_for_status()
            data = response.content
            suffix = image_suffix(data)
            if not suffix:
                snippet = data[:120].decode("utf-8", "replace").replace("\n", " ")
                raise RuntimeError(f"gateway did not return an image: {snippet}")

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


class LabelHandler(BaseHTTPRequestHandler):
    server_version = "CaptchaLabeler/1.0"

    # Injected by make_server via class attributes.
    inbox: Path
    sample_root: Path
    provider: str
    mode: str
    fetcher: Fetcher | None = None
    prefetch: int = 2

    def log_message(self, fmt, *args):  # quieter than the default access log
        sys.stderr.write("labeler: " + (fmt % args) + "\n")

    def _json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _error(self, status: int, message: str) -> None:
        self._json(status, {"error": message})

    def do_GET(self):  # noqa: N802 - BaseHTTPRequestHandler API
        if self.path in ("/", "/index.html"):
            body = INDEX_HTML.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == "/api/state":
            self._json(
                200,
                {
                    "mode": self.mode,
                    "remaining": len(inbox_images(self.inbox)),
                },
            )
            return
        if self.path == "/api/next":
            images = inbox_images(self.inbox)
            retry_after = 0.0
            if len(images) < self.prefetch and self.fetcher is not None:
                retry_after = self.fetcher.retry_after()
                if retry_after <= 0:
                    if self.fetcher.daily_allowed():
                        try:
                            self.fetcher.fetch()
                        except Exception as exc:  # noqa: BLE001 - gateway/network
                            self.log_message("fetch failed: %s", exc)
                            self._json(
                                200,
                                {"remaining": 0, "retry_after": 60, "error": str(exc)},
                            )
                            return
                    else:
                        self._json(
                            200,
                            {"remaining": 0, "daily_cap": True},
                        )
                        return
                images = inbox_images(self.inbox)
            if not images:
                self._json(
                    200,
                    {"remaining": 0, "retry_after": math.ceil(retry_after)},
                )
                return
            path = images[0]
            try:
                with Image.open(path) as image:
                    width, height = image.size
                data = path.read_bytes()
            except Exception as exc:  # noqa: BLE001 - corrupt fetch
                path.rename(path.with_suffix(path.suffix + ".bad"))
                self._error(500, f"cannot read {path.name}: {exc}")
                return
            suffix = "jpeg" if path.suffix.lower() in (".jpg", ".jpeg") else path.suffix.lstrip(".")
            self._json(
                200,
                {
                    "name": path.name,
                    "image": f"data:image/{suffix};base64," + base64.b64encode(data).decode(),
                    "width": width,
                    "height": height,
                    "remaining": len(images),
                },
            )
            return
        self._error(404, "not found")

    def do_POST(self):  # noqa: N802 - BaseHTTPRequestHandler API
        length = int(self.headers.get("Content-Length", "0") or 0)
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self._error(400, "invalid JSON")
            return
        name = str(payload.get("name", ""))
        if not name or "/" in name or "\\" in name or name.startswith("."):
            self._error(400, "invalid file name")
            return
        path = self.inbox / name
        if not path.is_file():
            self._error(404, "image not found (already labeled?)")
            return
        gateways = gateway_index(self.inbox)
        gateway = gateways.get(name, "")

        try:
            if self.path == "/api/save":
                points = payload.get("points") or []
                if not isinstance(points, list) or not 1 <= len(points) <= 10:
                    self._error(400, "expected 1..10 points")
                    return
                saved = save_sample(
                    sample_root=self.sample_root,
                    provider=self.provider,
                    image_path=path,
                    gateway=gateway,
                    kind="click",
                    points=points,
                    mode="click",
                )
                self._json(
                    200,
                    {
                        "saved": str(saved) if saved else "duplicate",
                        "remaining": len(inbox_images(self.inbox)),
                    },
                )
                return
            if self.path == "/api/text":
                saved = save_sample(
                    sample_root=self.sample_root,
                    provider=self.provider,
                    image_path=path,
                    gateway=gateway,
                    kind="text",
                    code=str(payload.get("code", "")),
                    mode="text",
                )
                self._json(
                    200,
                    {
                        "saved": str(saved) if saved else "duplicate",
                        "remaining": len(inbox_images(self.inbox)),
                    },
                )
                return
            if self.path == "/api/skip":
                skipped = self.inbox / "skipped"
                skipped.mkdir(exist_ok=True)
                shutil.move(str(path), str(skipped / name))
                self._json(200, {"remaining": len(inbox_images(self.inbox))})
                return
        except Exception as exc:  # noqa: BLE001 - surface storage errors
            self._error(500, str(exc))
            return
        self._error(404, "not found")


def make_server(
    inbox: Path,
    sample_root: Path,
    provider: str,
    mode: str,
    port: int,
    fetcher: Fetcher | None = None,
    prefetch: int = 2,
):
    handler = type(
        "BoundLabelHandler",
        (LabelHandler,),
        {
            "inbox": inbox,
            "sample_root": sample_root,
            "provider": provider,
            "mode": mode,
            "fetcher": fetcher,
            "prefetch": prefetch,
        },
    )
    return ThreadingHTTPServer(("127.0.0.1", port), handler)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--inbox", type=Path, default=default_inbox())
    parser.add_argument("--samples", type=Path, default=default_samples())
    parser.add_argument("--provider", default="atrust")
    parser.add_argument("--mode", choices=["click", "text"], default="click")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="open the browser")
    parser.add_argument("--profile", help="vpngui profile (id or name) to fetch with")
    parser.add_argument("--gateway", help="gateway URL to fetch with (instead of --profile)")
    parser.add_argument("--insecure", action="store_true", help="skip TLS verification")
    parser.add_argument("--ca-file", help="CA bundle (PEM)")
    parser.add_argument(
        "--fetch-interval",
        type=float,
        default=20.0,
        help="minimum seconds between fetches (default: %(default)s)",
    )
    parser.add_argument(
        "--fetch-jitter",
        type=float,
        default=5.0,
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
        default=2,
        help="fetch when fewer than N images are queued (default: %(default)s)",
    )
    parser.add_argument(
        "--no-fetch",
        action="store_true",
        help="label existing images only (no gateway access)",
    )
    args = parser.parse_args(argv)

    if not args.inbox.is_dir():
        print(
            f"inbox not found: {args.inbox}\nfetch some images first:\n"
            "  vpnc captcha-samples fetch --profile <name> --count 5 --interval 30s",
            file=sys.stderr,
        )
        return 1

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
                "labeler: no --profile/--gateway, existing images only", file=sys.stderr
            )

    server = make_server(
        args.inbox,
        args.samples,
        args.provider,
        args.mode,
        args.port,
        fetcher,
        max(1, args.prefetch),
    )
    url = f"http://127.0.0.1:{args.port}/"
    print(f"labeler: {len(inbox_images(args.inbox))} image(s) in {args.inbox}")
    print(f"labeler: {url} (Ctrl+C to stop)")
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nlabeler: stopped")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
