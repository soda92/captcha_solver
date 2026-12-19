"""测量 VONE 求解器在真实网关上的通过率。

每次迭代：匿名获取一张新的验证码，用当前的 ``vone.pth``（beam-4）求解，
然后用一次性的 ``captcha-verify`` 账号提交答案。网关会先校验验证码再校验
凭据，因此 ``accepted`` 为真表示求解器答对了。

默认保持礼貌频率：30 个样本，间隔 12 秒加随机抖动，逐个串行执行。每次提交
都是一次登录尝试，请勿在紧凑循环中运行。脚本每轮向 ``--out`` 写入一行 JSON，
并在最后打印汇总结果。

    uv run --extra click python -m clickcaptcha.measure_vone --count 30
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shlex
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from clickcaptcha.labeler.config import (
    app_config_dir,
    default_inbox,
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


def predict_with_command(command: str, image_path: Path, timeout: float = 20.0) -> dict:
    """用外部可执行求解器（PNG 经 stdin）预测；兼容纯文本或 JSON 输出。"""
    proc = subprocess.run(
        shlex.split(command),
        input=image_path.read_bytes(),
        capture_output=True,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", "replace").strip() or f"exit {proc.returncode}"
        raise RuntimeError(f"solver failed: {detail}")
    raw = proc.stdout.decode("utf-8", "replace").strip()
    if not raw:
        raise RuntimeError("solver returned empty output")
    text = raw.splitlines()[0].strip()
    confidence = None
    margin = None
    try:
        payload = json.loads(raw)
    except ValueError:
        payload = None
    if isinstance(payload, dict):
        text = str(payload.get("text") or payload.get("code") or "").strip()
        if payload.get("confidence") is not None:
            confidence = float(payload["confidence"])
        if payload.get("margin") is not None:
            margin = float(payload["margin"])
    # 统一成 measure_vone 使用的归一化对数概率（<=0）；若求解器给的是
    # 平均字符概率（0..1），取对数保持一致。
    if confidence is not None and confidence > 0:
        confidence = math.log(confidence)
    return {
        "text": text,
        "confidence": round(confidence, 3) if confidence is not None else None,
        "margin": round(margin, 3) if margin is not None else None,
    }


def save_rejected_to_inbox(
    image_path: Path,
    inbox: Path,
    fetch_record: dict,
    gateway: str,
    prediction: dict,
) -> bool:
    """把网关拒绝的实时样本复制到标注器收件箱，供人工重新标注。"""
    inbox.mkdir(parents=True, exist_ok=True)
    destination = inbox / image_path.name
    if destination.exists():
        return False
    shutil.copyfile(image_path, destination)
    os.chmod(destination, 0o600)
    record = {
        "file": destination.name,
        "sha256": fetch_record.get("sha256", ""),
        "gateway": fetch_record.get("gateway") or gateway,
        "bytes": destination.stat().st_size,
        "fetched_at": fetch_record.get("fetched_at")
        or time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "source": "live-measure-miss",
        "predicted_code": prediction.get("text", ""),
        "predicted_confidence": prediction.get("confidence"),
    }
    with (inbox / "index.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    os.chmod(inbox / "index.jsonl", 0o600)
    return True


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
        action=argparse.BooleanOptionalAction,
        default=True,
        help="store gateway-accepted answers as verified samples (assisted; default: on)",
    )
    parser.add_argument(
        "--solver-cmd",
        help="external solver command reading PNG on stdin (e.g. pure-Go vonesolve)",
    )
    parser.add_argument("--solver-timeout", type=float, default=20.0)
    parser.add_argument(
        "--save-rejected",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="copy gateway-rejected captchas into the labeler inbox for manual relabeling (default: on)",
    )
    parser.add_argument(
        "--rejected-inbox",
        type=Path,
        default=None,
        help="target inbox for --save-rejected (default: labeler VONE inbox)",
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
    if args.solver_cmd:
        model_tag = "cmd:" + args.solver_cmd
    else:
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
                except Exception as exc:  # noqa: BLE001 - 网关/网络
                    print(f"{index}: fetch error: {exc}", flush=True)
                    time.sleep(60)
                    continue
                if path is not None:
                    break
                time.sleep(min(max(1.0, fetcher.retry_after()), 60))
            if path is None:
                print("no image after retries; stopping", flush=True)
                break

            try:
                if args.solver_cmd:
                    prediction = predict_with_command(
                        args.solver_cmd, path, args.solver_timeout
                    )
                else:
                    prediction = predict_text_sample(path, "")
            except Exception as exc:  # noqa: BLE001 - 外部求解器/模型失败
                print(f"{index}: solver error: {exc}; skipping", flush=True)
                time.sleep(args.interval)
                continue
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
            except Exception as exc:  # noqa: BLE001 - 网关/网络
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
            if not accepted and args.save_rejected:
                target_inbox = args.rejected_inbox or default_inbox("vone")
                if save_rejected_to_inbox(
                    path,
                    target_inbox,
                    fetch_records(inbox).get(path.name, {}),
                    gateway,
                    prediction,
                ):
                    print(f"queued rejected captcha for relabeling: {path.name}", flush=True)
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
                except Exception as exc:  # noqa: BLE001 - 存储边界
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
