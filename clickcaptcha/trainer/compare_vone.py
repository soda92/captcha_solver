"""在相同数据与验证切分下比较 VONE 的简化 CRNN 与 BiLSTM 架构。

复用已有的 ``clickcaptcha.trainer.train_vone``，不会覆盖生产模型 ``vone.pth``。
每个架构/随机种子使用独立输出文件，最后输出表格和 ``comparison.json``。

示例::

    ./.venv/bin/python -m clickcaptcha.trainer.compare_vone \
        --epochs 150 --seeds 0,1 --verified-only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

from clickcaptcha.labeler.config import default_samples
from solver.ml_solver import build_crnn

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INIT = REPO_ROOT / "model_phis.pth"
DEFAULT_OUT_DIR = REPO_ROOT / "clickcaptcha" / "models" / "compare"


def parse_csv(value: str, cast):
    return [cast(item.strip()) for item in value.split(",") if item.strip()]


def index_fingerprint(samples: Path, provider: str) -> str | None:
    path = Path(samples) / provider / "index.jsonl"
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_command(
    args, arch: str, split_seed: int, init_seed: int, out_path: Path
) -> list[str]:
    command = [
        sys.executable,
        "-m",
        "clickcaptcha.trainer.train_vone",
        "--samples",
        str(args.samples),
        "--provider",
        args.provider,
        "--arch",
        arch,
        "--epochs",
        str(args.epochs),
        "--batch",
        str(args.batch),
        "--lr",
        str(args.lr),
        "--lr-schedule",
        args.lr_schedule,
        "--warmup-epochs",
        str(args.warmup_epochs),
        "--dropout",
        str(args.dropout),
        "--seed",
        str(split_seed),
        "--split-seed",
        str(split_seed),
        "--init-seed",
        str(init_seed),
        "--val-fraction",
        str(args.val_fraction),
        "--img-width",
        str(args.img_width),
        "--img-height",
        str(args.img_height),
        "--out",
        str(out_path),
        "--no-keep-best",
    ]
    if args.collapse_patience > 0:
        command.extend(
            [
                "--collapse-patience",
                str(args.collapse_patience),
                "--collapse-threshold",
                str(args.collapse_threshold),
            ]
        )
    if args.case_insensitive:
        command.append("--case-insensitive")
    if args.augment:
        command.append("--augment")
    if args.verified_only:
        command.append("--verified-only")
    if args.init and not args.no_init:
        if Path(args.init).is_file():
            command.extend(["--init", str(args.init)])
        else:
            print(f"warning: init checkpoint not found: {args.init}", flush=True)
    if args.export:
        command.append("--export")
    if args.cpu:
        command.append("--cpu")
    return command


def inspect_checkpoint(path: Path) -> dict:
    """读取 checkpoint 统计参数量、文件大小和 CPU 单张推理延迟。"""
    checkpoint = torch.load(path, map_location="cpu")
    model = build_crnn(
        str(checkpoint.get("arch", "bilstm")), len(checkpoint.get("classes", []))
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    params = sum(parameter.numel() for parameter in model.parameters())
    width = int(checkpoint.get("img_width", 200))
    height = int(checkpoint.get("img_height", 60))
    dummy = torch.randn(1, 1, height, width)
    times = []
    with torch.no_grad():
        model(dummy)
        for _ in range(10):
            started = time.perf_counter()
            model(dummy)
            times.append((time.perf_counter() - started) * 1000.0)
    onnx_path = path.with_suffix(".onnx")
    return {
        "params": params,
        "checkpoint_bytes": path.stat().st_size,
        "onnx_bytes": onnx_path.stat().st_size if onnx_path.is_file() else None,
        "cpu_ms": round(statistics.median(times), 2),
    }


def summarize(rows: list[dict]) -> dict:
    summary: dict[str, dict] = {}
    for arch in sorted({row["arch"] for row in rows}):
        items = [row for row in rows if row["arch"] == arch]
        summary[arch] = {
            "runs": len(items),
            "exact_mean": round(
                statistics.fmean(float(item["exact"]) for item in items), 4
            ),
            "char_mean": round(
                statistics.fmean(float(item["char_accuracy"]) for item in items), 4
            ),
            "beam_exact_mean": round(
                statistics.fmean(float(item.get("beam_exact", 0)) for item in items),
                4,
            ),
            "beam_char_mean": round(
                statistics.fmean(
                    float(item.get("beam_char_accuracy", 0)) for item in items
                ),
                4,
            ),
            "collapsed_runs": sum(int(bool(item.get("collapsed"))) for item in items),
            "params": items[0]["params"],
            "checkpoint_mb": round(items[0]["checkpoint_bytes"] / 1_048_576, 2),
            "onnx_mb": (
                round(items[0]["onnx_bytes"] / 1_048_576, 2)
                if items[0].get("onnx_bytes")
                else None
            ),
            "cpu_ms_mean": round(
                statistics.fmean(float(item["cpu_ms"]) for item in items), 2
            ),
        }
    return summary


def print_table(rows: list[dict], summary: dict) -> None:
    print("\n=== VONE 架构对比 ===", flush=True)
    print(
        f"{'arch':<10}{'split':<6}{'init':<5}{'exact':>8}{'char':>8}"
        f"{'beam_ex':>9}{'beam_ch':>9}{'params':>10}{'ckptMB':>8}"
        f"{'onnxMB':>8}{'cpu_ms':>8}{'flag':>7}",
        flush=True,
    )
    for row in rows:
        onnx_mb = row.get("onnx_bytes")
        flag = "COLL" if row.get("collapsed") else ""
        print(
            f"{row['arch']:<10}{row['split_seed']:<6}{row['init_seed']:<5}"
            f"{row['exact']:>8.3f}"
            f"{row['char_accuracy']:>8.3f}"
            f"{row.get('beam_exact', 0):>9.3f}"
            f"{row.get('beam_char_accuracy', 0):>9.3f}"
            f"{row['params']:>10}"
            f"{row['checkpoint_bytes'] / 1_048_576:>8.2f}"
            f"{(onnx_mb / 1_048_576) if onnx_mb else 0:>8.2f}"
            f"{row['cpu_ms']:>8.2f}"
            f"{flag:>7}",
            flush=True,
        )
    print("\n--- 按架构平均 ---", flush=True)
    for arch, item in summary.items():
        print(
            f"{arch:<10} exact {item['exact_mean']:.3f} "
            f"char {item['char_mean']:.3f} "
            f"beam_exact {item['beam_exact_mean']:.3f} "
            f"beam_char {item['beam_char_mean']:.3f} "
            f"collapsed {item['collapsed_runs']}/{item['runs']} "
            f"params {item['params']} "
            f"cpu {item['cpu_ms_mean']} ms",
            flush=True,
        )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--samples", type=Path, default=default_samples())
    parser.add_argument("--provider", default="vone")
    parser.add_argument("--arches", default="crnn,bilstm")
    parser.add_argument("--seeds", default="0,1")
    parser.add_argument(
        "--split-seeds",
        default="",
        help="optional split seeds; enables split x init grid with --init-seeds",
    )
    parser.add_argument(
        "--init-seeds",
        default="",
        help="optional init seeds for grid mode (default: use --seeds)",
    )
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant")
    parser.add_argument("--warmup-epochs", type=int, default=0)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--collapse-patience", type=int, default=20)
    parser.add_argument("--collapse-threshold", type=float, default=0.12)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--img-width", type=int, default=200)
    parser.add_argument("--img-height", type=int, default=60)
    parser.add_argument(
        "--case-insensitive",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--augment",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--verified-only",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--init", type=Path, default=DEFAULT_INIT)
    parser.add_argument("--no-init", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--export",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    arches = parse_csv(args.arches, str)
    seeds = parse_csv(args.seeds, int)
    for arch in arches:
        if arch not in ("crnn", "bilstm", "gru", "crnn_conv"):
            parser.error(f"unsupported arch: {arch}")
    if not arches or not seeds:
        parser.error("--arches and --seeds must not be empty")
    split_seeds = parse_csv(args.split_seeds, int) if args.split_seeds else []
    init_seeds = parse_csv(args.init_seeds, int) if args.init_seeds else []
    grid_mode = bool(split_seeds or init_seeds)
    if grid_mode:
        split_seeds = split_seeds or seeds
        init_seeds = init_seeds or seeds
        runs = [
            (arch, split_seed, init_seed)
            for split_seed in split_seeds
            for init_seed in init_seeds
            for arch in arches
        ]
    else:
        runs = [
            (arch, seed, seed)
            for seed in seeds
            for arch in arches
        ]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    commands: list[dict] = []
    dataset_fingerprint = index_fingerprint(args.samples, args.provider)
    for arch, split_seed, init_seed in runs:
        if split_seed == init_seed:
            out_name = f"vone_{arch}_seed{split_seed}.pth"
        else:
            out_name = f"vone_{arch}_split{split_seed}_init{init_seed}.pth"
        out_path = args.out_dir / out_name
        command = build_command(args, arch, split_seed, init_seed, out_path)
        commands.append(
            {
                "arch": arch,
                "split_seed": split_seed,
                "init_seed": init_seed,
                "out": str(out_path),
                "command": command,
            }
        )
        print("+", " ".join(command), flush=True)
        if args.dry_run:
            continue
        started = time.time()
        subprocess.run(command, check=True)
        if index_fingerprint(args.samples, args.provider) != dataset_fingerprint:
            raise RuntimeError(
                "dataset index changed during the comparison run; "
                "keep datasets/<provider> stable while comparing"
            )
        metrics_path = out_path.with_suffix(".json")
        if not metrics_path.is_file():
            raise RuntimeError(f"missing metrics: {metrics_path}")
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        inspect = inspect_checkpoint(out_path)
        rows.append(
            {
                "arch": arch,
                "seed": split_seed,
                "split_seed": split_seed,
                "init_seed": init_seed,
                "out": str(out_path),
                "elapsed_seconds": round(time.time() - started, 1),
                "train_images": metrics.get("train_images"),
                "val_images": metrics.get("val_images"),
                "epochs": metrics.get("epochs"),
                "best_epoch": metrics.get("best_epoch"),
                "collapsed": bool(metrics.get("collapsed")),
                "prediction_samples": metrics.get("prediction_samples"),
                "exact": metrics.get("exact"),
                "char_accuracy": metrics.get("char_accuracy"),
                "beam_exact": metrics.get("beam_exact"),
                "beam_char_accuracy": metrics.get("beam_char_accuracy"),
                "loss": metrics.get("loss"),
                "val_sha256": metrics.get("val_sha256"),
                **inspect,
            }
        )

    if args.dry_run:
        print(json.dumps(commands, indent=2), flush=True)
        return 0

    for split_seed in sorted({row["split_seed"] for row in rows}):
        split_hashes = {
            tuple(row.get("val_sha256") or [])
            for row in rows
            if row["split_seed"] == split_seed
        }
        if len(split_hashes) > 1:
            raise RuntimeError(
                f"split seed {split_seed} produced different validation splits"
            )
    summary = summarize(rows)
    print_table(rows, summary)
    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "config": {
            "samples": str(args.samples),
            "dataset_fingerprint": dataset_fingerprint,
            "provider": args.provider,
            "arches": arches,
            "seeds": seeds,
            "split_seeds": split_seeds if grid_mode else None,
            "init_seeds": init_seeds if grid_mode else None,
            "epochs": args.epochs,
            "batch": args.batch,
            "lr": args.lr,
            "lr_schedule": args.lr_schedule,
            "warmup_epochs": args.warmup_epochs,
            "dropout": args.dropout,
            "collapse_patience": args.collapse_patience,
            "collapse_threshold": args.collapse_threshold,
            "val_fraction": args.val_fraction,
            "img_width": args.img_width,
            "img_height": args.img_height,
            "case_insensitive": args.case_insensitive,
            "augment": args.augment,
            "verified_only": args.verified_only,
            "init": None if args.no_init else str(args.init),
        },
        "rows": rows,
        "summary": summary,
    }
    (args.out_dir / "comparison.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nsaved {args.out_dir / 'comparison.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
