"""Measure live VONE solver acceptance against the gateway.

For each iteration: fetch a fresh CAPTCHA anonymously, solve it with the
current ``vone.pth`` (beam-4), then submit the answer with the throwaway
``captcha-verify`` account. The gateway validates the CAPTCHA before the
credentials, so ``accepted`` means the solver was right.

Polite by default: 30 samples, 12 s interval + jitter, one at a time. Each
submission is a login attempt; do not run this in a tight loop. It writes one
JSON line per iteration to ``--out`` and prints a summary at the end.

    uv run --extra click python -m clickcaptcha.measure_vone --count 30
"""

from __future__ import annotations

import argparse
import json
import random
import tempfile
import time
from pathlib import Path

from clickcaptcha.labeler.config import (
    app_config_dir,
    default_samples,
    fetch_records,
    load_profile,
)
from clickcaptcha.labeler.evaluation import predict_text_sample
from clickcaptcha.labeler.fetch import VoneFetcher
from clickcaptcha.labeler.store import save_sample

DEFAULT_OUT = app_config_dir() / "vone-live-measure.jsonl"


def bucket(confidence) -> str:
    if confidence is None:
        return "unknown"
    if confidence >= -0.45:
        return "high"
    if confidence >= -0.7:
        return "medium"
    return "low"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--profile", default="大红门Vone-AI6")
    parser.add_argument("--gateway", help="override the profile gateway")
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--interval", type=float, default=12.0)
    parser.add_argument("--jitter", type=float, default=3.0)
    parser.add_argument("--max-errors", type=int, default=3)
    parser.add_argument(
        "--save-samples",
        action="store_true",
        help="store gateway-accepted answers as verified samples (assisted)",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    if not 1 <= args.count <= 200:
        parser.error("--count must be 1..200")

    gateway = args.gateway
    if not gateway:
        gateway, _verify = load_profile(args.profile, app_config_dir())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("", encoding="utf-8")

    results: list[dict] = []
    errors = 0
    saved_count = 0
    model_path = (
        Path(__file__).resolve().parents[1] / "clickcaptcha" / "models" / "vone.pth"
    )
    try:
        stat = model_path.stat()
        model_tag = f"{stat.st_mtime}:{stat.st_size}"
    except OSError:
        model_tag = ""
    with tempfile.TemporaryDirectory(prefix="vone-measure-") as tmp:
        inbox = Path(tmp)
        fetcher = VoneFetcher(
            gateway=gateway,
            verify=False,
            inbox=inbox,
            interval=args.interval,
            jitter=args.jitter,
            max_per_day=args.count + 20,
            logf=lambda message: print(f"fetch: {message}", flush=True),
        )
        for index in range(1, args.count + 1):
            path = None
            for _attempt in range(6):
                try:
                    path = fetcher.fetch()
                except Exception as exc:  # noqa: BLE001 - gateway/network
                    print(f"{index}: fetch error: {exc}", flush=True)
                    time.sleep(60)
                    continue
                if path is not None:
                    break
                time.sleep(min(max(1.0, fetcher.retry_after()), 60))
            if path is None:
                print("no image after retries; stopping", flush=True)
                break

            prediction = predict_text_sample(path, "")
            code = str(prediction.get("text") or "")
            if not code:
                print(
                    f"{index}: empty model answer; skipping (no login attempt)",
                    flush=True,
                )
                time.sleep(args.interval)
                continue
            cgid = fetch_records(inbox).get(path.name, {}).get("cgid")
            try:
                result = fetcher.verify_code(code, cgid)
            except Exception as exc:  # noqa: BLE001 - gateway/network
                errors += 1
                record = {
                    "i": index,
                    "code": code,
                    "confidence": prediction.get("confidence"),
                    "margin": prediction.get("margin"),
                    "accepted": None,
                    "error": str(exc),
                    "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                }
                results.append(record)
                with args.out.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                print(f"{index}/{args.count}: verify error: {exc}", flush=True)
                if errors >= args.max_errors:
                    print(f"{errors} consecutive errors; stopping", flush=True)
                    break
                time.sleep(60)
                continue
            errors = 0
            accepted = bool(result["accepted"])
            record = {
                "i": index,
                "code": code,
                "confidence": prediction.get("confidence"),
                "margin": prediction.get("margin"),
                "accepted": accepted,
                "ret": result.get("ret"),
                "message": result.get("message"),
                "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            }
            results.append(record)
            with args.out.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            if accepted and args.save_samples:
                extra = {
                    "source": "measure",
                    "assisted": True,
                    "suggestion": code,
                    "suggestion_exact": True,
                    "suggestion_distance": 0,
                    "suggestion_confidence": prediction.get("confidence"),
                    "suggestion_margin": prediction.get("margin"),
                }
                if model_tag:
                    extra["suggestion_model"] = model_tag
                try:
                    saved = save_sample(
                        sample_root=default_samples(),
                        provider="vone",
                        image_path=path,
                        gateway=gateway,
                        kind="text",
                        code=code,
                        mode="text",
                        verified=True,
                        extra=extra,
                    )
                except Exception as exc:  # noqa: BLE001 - storage boundary
                    print(f"saved sample failed: {exc}", flush=True)
                else:
                    if saved:
                        saved_count += 1
                        print(f"saved {saved.name}", flush=True)
                    else:
                        print("sample already in the store", flush=True)
            valid = [row for row in results if row.get("accepted") is not None]
            accepted_count = sum(1 for row in valid if row["accepted"])
            print(
                f"{index}/{args.count}: {'OK  ' if accepted else 'MISS'} {code} "
                f"conf={prediction.get('confidence')} "
                f"-> {accepted_count}/{len(valid)} "
                f"({accepted_count / len(valid):.0%})",
                flush=True,
            )
            if index < args.count:
                time.sleep(args.interval + random.uniform(0, args.jitter))

    valid = [row for row in results if row.get("accepted") is not None]
    accepted_count = sum(1 for row in valid if row["accepted"])
    buckets: dict[str, dict] = {}
    for row in valid:
        name = bucket(row.get("confidence"))
        entry = buckets.setdefault(name, {"rows": 0, "accepted": 0})
        entry["rows"] += 1
        entry["accepted"] += int(row["accepted"])
    for entry in buckets.values():
        entry["rate"] = round(entry["accepted"] / entry["rows"], 4)
    summary = {
        "gateway": gateway,
        "valid": len(valid),
        "accepted": accepted_count,
        "rate": round(accepted_count / len(valid), 4) if valid else None,
        "errors": errors,
        "saved": saved_count,
        "buckets": buckets,
        "out": str(args.out),
    }
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
