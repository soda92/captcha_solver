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
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from clickcaptcha.labeler.config import default_samples
from clickcaptcha.labeler.store import load_index
from solver.ml_solver import CRNN, build_crnn, ctc_prefix_beam_decode
from solver.utils import ImgUtil

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models" / "vone.pth"
DEFAULT_CHARSET = string.digits + string.ascii_letters


def default_charset() -> str:
    return DEFAULT_CHARSET


def decode(indices, idx_to_char) -> str:
    output = []
    previous = 0
    for index in indices:
        index = int(index)
        # 贪婪 CTC 解码：去掉空白符（0）并合并连续重复字符。
        if index != 0 and index != previous:
            output.append(idx_to_char[index])
        previous = index
    return "".join(output)


class VoneDataset(Dataset):
    """一次性预处理 VONE 图像，并将标签转换为类别索引。"""

    def __init__(
        self,
        entries: list[dict],
        charset: str,
        case_insensitive: bool = False,
        augment: bool = False,
        img_width: int = 200,
        img_height: int = 60,
    ):
        self.case_insensitive = case_insensitive
        self.augment = augment
        self.img_width = img_width
        self.img_height = img_height
        self.rng = random.Random(0)
        self.util = ImgUtil((img_width, img_height))
        self.classes = ["-"] + list(charset)
        self.char_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.idx_to_char = {i: c for c, i in self.char_to_idx.items()}
        self.items = []
        skipped = 0
        for entry in entries:
            label = str(entry.get("label") or "")
            if getattr(self, "case_insensitive", False):
                label = label.upper()
            path = entry.get("_file")
            if not label or not path:
                skipped += 1
                continue
            target = [self.char_to_idx[c] for c in label if c in self.char_to_idx]
            if len(target) != len(label):
                skipped += 1
                continue
            try:
                image = self.util.preprocess(path)
                if augment:
                    image = self._augment(image)
                array = np.asarray(image, dtype=np.float32) / 255.0
            except Exception:  # noqa: BLE001 - 无法读取的样本
                skipped += 1
                continue
            self.items.append((torch.from_numpy(array)[None, :, :], target))
        self.skipped = skipped

    def _augment(self, image: Image.Image) -> Image.Image:
        angle = self.rng.uniform(-4, 4)
        image = image.rotate(angle, resample=Image.BICUBIC, fillcolor=255)
        scale = self.rng.uniform(0.95, 1.05)
        width, height = image.size
        image = image.resize(
            (max(8, int(width * scale)), max(8, int(height * scale))), Image.BILINEAR
        ).resize((width, height), Image.BILINEAR)
        array = np.asarray(image, dtype=np.float32)
        array = np.clip(
            array * self.rng.uniform(0.9, 1.1) + self.rng.uniform(-12, 12), 0, 255
        )
        # 验证集始终是二值图（0/255）；增强后必须重新二值化，否则训练集
        # 会出现灰度边缘，与验证分布不一致。
        binary = np.where(array > 127.5, 255, 0).astype(np.uint8)
        return Image.fromarray(binary)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


def collate(batch):
    """堆叠图像并展平变长的 CTC 目标序列。"""
    images = torch.stack([item[0] for item in batch])
    targets = [torch.tensor(item[1], dtype=torch.long) for item in batch]
    lengths = torch.tensor([len(t) for t in targets], dtype=torch.long)
    return images, torch.cat(targets), lengths


def load_vone_entries(
    samples_root: Path, provider: str, *, verified_only: bool = False
) -> list[dict]:
    entries = [
        entry
        for entry in load_index(samples_root, provider)
        if entry.get("kind", "text") == "text"
        and entry.get("label")
        and entry.get("_file")
    ]
    if verified_only:
        entries = [entry for entry in entries if entry.get("verified")]
    return entries


def edit_distance(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (ca != cb),
                )
            )
        previous = current
    return previous[-1]


def evaluate(
    model: CRNN, dataset: VoneDataset, device, criterion=None, beam_len=None
) -> dict:
    if len(dataset) == 0:
        return {"images": 0, "exact": 0.0, "exact_insensitive": 0.0}
    model.eval()
    loader = DataLoader(dataset, batch_size=16, shuffle=False, collate_fn=collate)
    exact = 0
    insensitive = 0
    total = 0
    total_loss = 0.0
    char_correct = 0
    char_total = 0
    with torch.no_grad():
        for images, targets, lengths in loader:
            predictions = model(images.to(device))
            if criterion is not None:
                input_lengths = torch.full(
                    (images.size(0),), predictions.size(0), dtype=torch.long
                )
                total_loss += float(
                    criterion(
                        predictions, targets.to(device), input_lengths, lengths
                    ).item()
                ) * images.size(0)
            indices = predictions.argmax(dim=2).cpu().numpy()  # (T, B)
            position = 0
            for batch_index in range(images.size(0)):
                length = int(lengths[batch_index])
                target = targets[position : position + length].tolist()
                position += length
                expected = "".join(dataset.idx_to_char[i] for i in target)
                if beam_len:
                    prefix, _ = ctc_prefix_beam_decode(
                        predictions[:, batch_index, :].cpu().numpy(),
                        max_len=beam_len,
                        beam=24,
                    )
                    predicted = "".join(dataset.idx_to_char[i] for i in prefix)
                else:
                    predicted = decode(indices[:, batch_index], dataset.idx_to_char)
                total += 1
                exact += int(predicted == expected)
                insensitive += int(predicted.upper() == expected.upper())
                char_total += max(1, len(expected))
                char_correct += max(
                    0, len(expected) - edit_distance(predicted, expected)
                )
    result = {
        "images": total,
        "exact": round(exact / max(1, total), 4),
        "exact_insensitive": round(insensitive / max(1, total), 4),
        "char_accuracy": round(char_correct / max(1, char_total), 4),
    }
    if criterion is not None:
        result["loss"] = round(total_loss / max(1, total), 4)
    return result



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


def sample_predictions(model, dataset: VoneDataset, device, limit: int = 5) -> list[str]:
    """输出少量验证样本的预测与空白帧比例，用于诊断 CTC 塌缩。"""
    if len(dataset) == 0:
        return []
    model.eval()
    rows = []
    with torch.no_grad():
        for index in range(min(limit, len(dataset))):
            image, target = dataset[index]
            preds = model(image[None].to(device))[:, 0, :].cpu()
            indices = preds.argmax(dim=1).numpy()
            blank_rate = float((indices == 0).mean()) if len(indices) else 1.0
            predicted = decode(indices, dataset.idx_to_char) or "∅"
            expected = "".join(dataset.idx_to_char[i] for i in target)
            rows.append(f"{expected}->{predicted} (blank {blank_rate:.0%})")
    return rows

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
