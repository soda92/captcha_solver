"""为 TopSec VONE 文本验证码训练 CRNN 求解器。

样本来自 vpngui 样本库（``captcha-samples/vone``，类型为 ``text``），或任何采用
相同目录结构的目录。PHIS/EasyConnect 的抓取样本被有意排除在外：它们的字符集
和字体不同。

    uv run --no-dev python -m clickcaptcha.trainer.train_vone --epochs 60

字符集默认为数字 + ASCII 字母（区分大小写）；可用 ``--charset`` 覆盖。
包含其他字符的标签会被跳过。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import string
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from clickcaptcha.labeler.config import default_samples
from solver.ml_solver import build_crnn

from .vone_data import VoneDataset, collate, load_vone_entries  # noqa: F401
from .vone_eval import (  # noqa: F401
    edit_distance,
    evaluate,
    sample_predictions,
)

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models" / "vone.pth"
DEFAULT_CHARSET = string.digits + string.ascii_letters


def default_charset() -> str:
    return DEFAULT_CHARSET


def lr_factor(
    epoch: int,
    total_epochs: int,
    warmup_epochs: int = 0,
    schedule: str = "constant",
) -> float:
    """计算第 ``epoch``（从 1 开始）的学习率倍率。

    预热阶段从 0.1×lr 线性升到 lr；``cosine`` 在预热后平滑衰减到 0.05×lr。
    """
    if warmup_epochs > 0 and epoch <= warmup_epochs:
        if warmup_epochs == 1:
            warm = 1.0
        else:
            warm = 0.1 + 0.9 * (epoch - 1) / (warmup_epochs - 1)
    else:
        warm = 1.0
    if schedule == "cosine" and epoch > warmup_epochs:
        span = max(1, total_epochs - warmup_epochs)
        progress = min(1.0, (epoch - warmup_epochs) / span)
        warm *= 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))
    return warm


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--samples", type=Path, default=default_samples())
    parser.add_argument("--provider", default="vone")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--split-seed",
        type=int,
        default=None,
        help="random seed for train/val split (default: --seed)",
    )
    parser.add_argument(
        "--init-seed",
        type=int,
        default=None,
        help="random seed for weight init / training order (default: --seed)",
    )
    parser.add_argument(
        "--warmup-epochs",
        type=int,
        default=0,
        help="linear LR warmup epochs from 0.1*lr to lr (default: 0 = off)",
    )
    parser.add_argument(
        "--lr-schedule",
        choices=("constant", "cosine"),
        default="constant",
        help="post-warmup LR schedule (default: constant)",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.0,
        help="dropout before the classifier head, training only (default: 0)",
    )
    parser.add_argument(
        "--collapse-patience",
        type=int,
        default=0,
        help="abort after N epochs if best val char accuracy stays below threshold",
    )
    parser.add_argument(
        "--collapse-threshold",
        type=float,
        default=0.05,
        help="val char accuracy threshold for collapse detection (default: 0.05)",
    )
    parser.add_argument(
        "--charset", default="", help="override alphabet (default: digits + letters)"
    )
    parser.add_argument(
        "--case-insensitive",
        action="store_true",
        help="uppercase labels and use digits+A-Z (VONE accepts case-insensitive answers)",
    )
    parser.add_argument(
        "--verified-only",
        action="store_true",
        help="只使用网关已校验（verified=true）的样本",
    )
    parser.add_argument(
        "--init",
        type=Path,
        help="initialise convolution weights from a CRNN checkpoint (e.g. model_phis.pth)",
    )
    parser.add_argument(
        "--augment", action="store_true", help="rotate/scale/contrast augmentation"
    )
    parser.add_argument(
        "--img-width",
        type=int,
        default=200,
        help="preprocessed canvas width (default: %(default)s, native VONE)",
    )
    parser.add_argument(
        "--img-height",
        type=int,
        default=60,
        help="preprocessed canvas height; must pool to 1 (32/48/60 all work). "
        "The design doc says keep 48-60 to preserve thin lines "
        "(default: %(default)s, native VONE)",
    )
    parser.add_argument(
        "--arch",
        choices=("bilstm", "crnn", "crnn_conv", "gru"),
        default="bilstm",
        help="sequence head; bilstm stabilises CTC alignment (default: %(default)s)",
    )
    parser.add_argument(
        "--beam-eval",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="report length-constrained (4-char) beam metrics at the end",
    )
    parser.add_argument(
        "--keep-best",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="do not overwrite the current model when the new one scores worse",
    )
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--out", type=Path, default=DEFAULT_MODEL)
    parser.add_argument(
        "--export", action="store_true", help="also export ONNX next to the checkpoint"
    )
    parser.add_argument("--cpu", action="store_true", help="force CPU")
    args = parser.parse_args(argv)

    split_seed = args.seed if args.split_seed is None else args.split_seed
    init_seed = args.seed if args.init_seed is None else args.init_seed
    random.seed(init_seed)
    np.random.seed(init_seed)
    torch.manual_seed(init_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(init_seed)
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )

    if args.case_insensitive:
        charset = args.charset or (string.digits + string.ascii_uppercase)
    else:
        charset = args.charset or default_charset()
    entries = load_vone_entries(
        args.samples, args.provider, verified_only=args.verified_only
    )
    if not entries:
        print(
            f"no VONE text samples in {args.samples}/{args.provider}; "
            "collect some with the labeler (--provider vone)",
            flush=True,
        )
        return 1
    if len(entries) < 50:
        print(
            f"warning: only {len(entries)} samples; collect a few hundred before "
            "trusting the accuracy",
            flush=True,
        )

    random.Random(split_seed).shuffle(entries)
    val_count = max(1, int(len(entries) * args.val_fraction))
    validation = VoneDataset(
        entries[:val_count],
        charset,
        args.case_insensitive,
        False,
        args.img_width,
        args.img_height,
    )
    training = VoneDataset(
        entries[val_count:],
        charset,
        args.case_insensitive,
        args.augment,
        args.img_width,
        args.img_height,
    )
    print(
        f"training {len(training)} / validating {len(validation)} "
        f"(charset {len(training.classes)} classes, skipped {training.skipped + validation.skipped})",
        flush=True,
    )
    print(
        f"config arch={args.arch} split_seed={split_seed} init_seed={init_seed} "
        f"lr={args.lr} warmup={args.warmup_epochs} schedule={args.lr_schedule} "
        f"dropout={args.dropout} augment={args.augment}",
        flush=True,
    )
    if len(training) == 0:
        return 1

    model = build_crnn(args.arch, len(training.classes), dropout=args.dropout).to(
        device
    )
    if args.init:
        checkpoint = torch.load(args.init, map_location="cpu")
        state = checkpoint.get("state_dict", checkpoint)
        own = model.state_dict()
        loaded = 0
        for key, value in state.items():
            if key in own and own[key].shape == value.shape:
                own[key] = value
                loaded += 1
        model.load_state_dict(own)
        print(f"initialised {loaded} tensors from {args.init}", flush=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    loader = DataLoader(
        training, batch_size=args.batch, shuffle=True, collate_fn=collate
    )
    best_state = None
    best_metric = -1.0
    best_epoch = 0
    collapsed = False
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        factor = lr_factor(
            epoch, args.epochs, args.warmup_epochs, args.lr_schedule
        )
        for group in optimizer.param_groups:
            group["lr"] = args.lr * factor
        model.train()
        running = 0.0
        for images, targets, target_lengths in loader:
            images = images.to(device)
            predictions = model(images)
            input_lengths = torch.full(
                (images.size(0),), predictions.size(0), dtype=torch.long
            )
            loss = criterion(
                predictions,
                targets,
                input_lengths,
                target_lengths,
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            running += float(loss.item())
        metrics = evaluate(model, validation, device, criterion)
        print(
            f"epoch {epoch}/{args.epochs} loss {running / len(loader):.4f} "
            f"val loss {metrics.get('loss', float('nan')):.4f} "
            f"val char {metrics['char_accuracy']:.2f} "
            f"val exact {metrics['exact']:.2f} ({time.time() - started:.0f}s)",
            flush=True,
        )
        if metrics["char_accuracy"] > best_metric:
            best_metric = metrics["char_accuracy"]
            best_epoch = epoch
            best_state = {
                key: value.detach().clone() for key, value in model.state_dict().items()
            }
        if (
            args.collapse_patience > 0
            and epoch >= args.collapse_patience
            and best_metric < args.collapse_threshold
        ):
            collapsed = True
            print(
                f"collapse detected at epoch {epoch}: best val char {best_metric:.3f} "
                f"< {args.collapse_threshold:.3f} for {args.collapse_patience} epochs; "
                "aborting early",
                flush=True,
            )
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    metrics = evaluate(model, validation, device, criterion)
    if args.beam_eval and len(validation):
        beam_metrics = evaluate(model, validation, device, None, beam_len=4)
        metrics["beam_exact"] = beam_metrics["exact"]
        metrics["beam_char_accuracy"] = beam_metrics["char_accuracy"]
    metrics.update(
        {
            "train_images": len(training),
            "val_images": len(validation),
            "charset": charset,
            "arch": args.arch,
            "img_width": args.img_width,
            "img_height": args.img_height,
            "epochs": args.epochs,
            "best_epoch": best_epoch,
            "collapsed": collapsed,
            "seed": args.seed,
            "split_seed": split_seed,
            "init_seed": init_seed,
            "lr": args.lr,
            "warmup_epochs": args.warmup_epochs,
            "lr_schedule": args.lr_schedule,
            "dropout": args.dropout,
            "augment": args.augment,
            "collapse_patience": args.collapse_patience,
            "collapse_threshold": args.collapse_threshold,
            "val_sha256": [
                str(entry.get("image_sha256", "")) for entry in entries[:val_count]
            ],
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
    )
    if (collapsed or metrics.get("char_accuracy", 1.0) < 0.2) and len(validation):
        samples = sample_predictions(model, validation, device)
        metrics["prediction_samples"] = samples
        print("sample predictions: " + "; ".join(samples), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    target = args.out
    previous_json = args.out.with_suffix(".json")
    if args.keep_best and previous_json.exists():
        try:
            previous = json.loads(previous_json.read_text(encoding="utf-8"))
            old_score = float(previous.get("beam_exact", previous.get("exact", -1)))
            new_score = float(metrics.get("beam_exact", metrics.get("exact", -1)))
            if old_score > new_score:
                target = args.out.with_suffix(".candidate.pth")
                print(
                    f"new model {new_score:.3f} < current {old_score:.3f}; "
                    f"keeping the current model and writing {target}",
                    flush=True,
                )
        except (OSError, ValueError, TypeError):
            pass
    if target.exists():
        shutil.copy2(target, target.with_suffix(".prev.pth"))
        target_json = target.with_suffix(".json")
        if target_json.exists():
            shutil.copy2(target_json, target.with_suffix(".prev.json"))
    tmp = target.with_suffix(".tmp")
    torch.save(
        {
            "state_dict": model.state_dict(),
            "charset": charset,
            "classes": training.classes,
            "arch": args.arch,
            "img_width": args.img_width,
            "img_height": args.img_height,
            "dropout": args.dropout,
            "metrics": metrics,
        },
        tmp,
    )
    os.replace(tmp, target)
    target.with_suffix(".json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2), flush=True)
    print(f"saved {target}", flush=True)

    if args.export:
        onnx_path = args.out.with_suffix(".onnx")
        model.eval()
        torch.onnx.export(
            model,
            torch.randn(1, 1, args.img_height, args.img_width),
            str(onnx_path),
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={"input": {0: "batch"}, "output": {1: "batch"}},
        )
        (onnx_path.with_name(onnx_path.name + ".json")).write_text(
            json.dumps(
                {
                    "charset": charset,
                    "classes": training.classes,
                    "img_width": args.img_width,
                    "img_height": args.img_height,
                    "arch": args.arch,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"exported {onnx_path} (+ JSON sidecar)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
