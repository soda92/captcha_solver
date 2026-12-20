#!/usr/bin/env python3
"""配置驱动的通用线性 CRNN/CTC 训练与导出模块。

本模块不包含任何站点地址、字段或数据集名称；所有站点差异都通过调用方传入的
JSON 配置文件和标注目录提供，便于其他项目仅通过命令行复用。

用法::

    python -m trainer.generic_crnn \\
        --profile profile.json \\
        --data labeled/ \\
        --export model.bin \\
        --parity-dir parity/

配置文件字段（除 ``charset`` 与 ``label_length`` 外均有默认值）::

    {
      "charset": "0123456789",
      "blank": "-",
      "label_length": 4,
      "lowercase_labels": true,
      "arch": "crnn_conv",
      "dropout": 0.0,
      "image_width": 100,
      "image_height": 48,
      "preprocess": {
        "grayscale_weights": [299, 587, 114],
        "threshold_margin": 10,
        "min_threshold": 50
      },
      "export_magic": "CRNN2\\u0000\\u0000\\u0000"
    }

标注文件命名为 ``<label>_<任意后缀>.png``，训练/验证/测试集由后缀的 SHA-256
哈希按固定比例划分。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
import struct
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from solver.model import CRNN, CRNNConv, CRNNConv2

DEFAULT_IMAGE_HEIGHT = 32
SUPPORTED_ARCHS = ("linear", "crnn_conv", "crnn_conv2")


@dataclass(frozen=True)
class Profile:
    """训练任务的全部可配置项（来自调用方提供的 JSON）。"""

    charset: str
    blank: str
    label_length: int
    lowercase_labels: bool
    image_width: int
    image_height: int
    arch: str
    dropout: float
    grayscale_weights: tuple[int, int, int]
    threshold_margin: int
    min_threshold: int
    export_magic: bytes
    classes: str

    @classmethod
    def load(cls, path: Path) -> Profile:
        raw = json.loads(path.read_text(encoding="utf-8"))
        charset = str(raw.get("charset", ""))
        if not charset:
            raise ValueError("profile: charset is required")
        blank = str(raw.get("blank", "-"))
        if len(blank) != 1 or blank in charset:
            raise ValueError(
                "profile: blank must be one character not present in charset"
            )
        if len(set(charset)) != len(charset):
            raise ValueError("profile: charset must not contain duplicates")
        try:
            charset.encode("ascii")
            blank.encode("ascii")
        except UnicodeEncodeError as exc:
            raise ValueError("profile: charset and blank must be ASCII") from exc
        label_length = int(raw.get("label_length", 0))
        if label_length < 1:
            raise ValueError("profile: label_length must be >= 1")
        image_width = int(raw.get("image_width", 100))
        image_height = int(raw.get("image_height", DEFAULT_IMAGE_HEIGHT))
        if image_height < 8 or image_height % 8 != 0:
            raise ValueError("profile: image_height must be a positive multiple of 8")
        if image_width < 4 or image_width % 4 != 0:
            raise ValueError("profile: image_width must be a positive multiple of 4")
        arch = str(raw.get("arch", "linear"))
        if arch not in SUPPORTED_ARCHS:
            raise ValueError(
                f"profile: arch must be one of {', '.join(SUPPORTED_ARCHS)}"
            )
        dropout = float(raw.get("dropout", 0.0))
        if not 0.0 <= dropout < 1.0:
            raise ValueError("profile: dropout must be in [0, 1)")
        timesteps = image_width // 4
        if timesteps < 2 * label_length + 1:
            raise ValueError(
                f"profile: image_width gives {timesteps} timesteps, too few for label_length={label_length}"
            )
        pre = raw.get("preprocess") or {}
        weights = pre.get("grayscale_weights", [299, 587, 114])
        if (
            len(weights) != 3
            or any(int(w) < 0 for w in weights)
            or sum(int(w) for w in weights) <= 0
        ):
            raise ValueError(
                "profile: grayscale_weights must be three non-negative integers with a positive sum"
            )
        margin = int(pre.get("threshold_margin", 10))
        min_threshold = int(pre.get("min_threshold", 50))
        if not 0 <= min_threshold <= 255 or margin < 0:
            raise ValueError("profile: invalid threshold settings")
        magic_text = str(raw.get("export_magic", "CRNN1\x00\x00\x00"))
        try:
            magic = magic_text.encode("ascii")
        except UnicodeEncodeError as exc:
            raise ValueError("profile: export_magic must be ASCII") from exc
        if len(magic) != 8:
            raise ValueError("profile: export_magic must encode to exactly 8 bytes")
        classes = blank + "".join(sorted(charset))
        return cls(
            charset=charset,
            blank=blank,
            label_length=label_length,
            lowercase_labels=bool(raw.get("lowercase_labels", True)),
            image_width=image_width,
            image_height=image_height,
            arch=arch,
            dropout=dropout,
            grayscale_weights=tuple(int(w) for w in weights),  # type: ignore[arg-type]
            threshold_margin=margin,
            min_threshold=min_threshold,
            export_magic=magic,
            classes=classes,
        )

    @property
    def char_to_idx(self) -> dict[str, int]:
        return {ch: i for i, ch in enumerate(self.classes) if i > 0}

    @property
    def timesteps(self) -> int:
        return self.image_width // 4


def preprocess_rgb(rgb: np.ndarray, profile: Profile) -> np.ndarray:
    """按配置把 RGB 图像转成黑白画布，返回 (H, W) uint8（文字 0，背景 255）。

    Go 端推理必须复现同样的灰度、阈值、最近邻缩放和居中填充步骤。
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("expected an HxWx3 RGB array")
    wr, wg, wb = profile.grayscale_weights
    total_weight = wr + wg + wb
    r = rgb[..., 0].astype(np.uint32)
    g = rgb[..., 1].astype(np.uint32)
    b = rgb[..., 2].astype(np.uint32)
    gray = ((wr * r + wg * g + wb * b + total_weight // 2) // total_weight).astype(
        np.uint8
    )

    hist = np.bincount(gray.ravel(), minlength=256)
    background = int(hist.argmax())
    threshold = max(background - profile.threshold_margin, profile.min_threshold)
    binary = np.where(gray > threshold, 255, 0).astype(np.uint8)

    h, w = binary.shape
    target_h, target_w = profile.image_height, profile.image_width
    new_w = max(1, (w * target_h + h // 2) // h)
    if new_w > target_w:
        new_w = target_w
    ys = np.minimum((np.arange(target_h) * h) // target_h, h - 1)
    xs = np.minimum((np.arange(new_w) * w) // new_w, w - 1)
    resized = binary[np.ix_(ys, xs)]

    canvas = np.full((target_h, target_w), 255, dtype=np.uint8)
    x0 = (target_w - new_w) // 2
    canvas[:, x0 : x0 + new_w] = resized
    return canvas


def preprocess_file(path: Path, profile: Profile) -> np.ndarray:
    return preprocess_rgb(
        np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8), profile
    )


class LabeledCaptchaDataset(Dataset):
    """读取 ``<label>_<hash>.png`` 标注样本，并按配置做轻度仿射增强。"""

    def __init__(
        self, samples: list[tuple[Path, str]], profile: Profile, augment: bool
    ) -> None:
        self.samples = samples
        self.profile = profile
        self.augment = None
        if augment:
            from torchvision import transforms

            self.augment = transforms.RandomAffine(
                degrees=5, translate=(0.03, 0.03), scale=(0.9, 1.1), shear=3, fill=1.0
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        arr = preprocess_file(path, self.profile)
        x = torch.from_numpy(arr.astype(np.float32) / 255.0).unsqueeze(0)
        if self.augment is not None:
            x = self.augment(x)
        y = torch.tensor(
            [self.profile.char_to_idx[ch] for ch in label], dtype=torch.long
        )
        return x, y, label


def normalize_label(text: str, profile: Profile) -> str:
    return text.lower() if profile.lowercase_labels else text


def load_samples(
    data_dir: Path, profile: Profile, excluded_hashes: set[str] | None = None
) -> list[tuple[Path, str]]:
    if not data_dir.is_dir():
        raise ValueError(f"labeled data directory not found: {data_dir}")
    allowed = profile.char_to_idx
    excluded_hashes = excluded_hashes or set()
    samples: list[tuple[Path, str]] = []
    for path in sorted(data_dir.glob("*.png")):
        if "_" not in path.stem:
            continue
        suffix = path.stem.split("_", 1)[1]
        if suffix in excluded_hashes:
            continue
        label = normalize_label(path.stem.split("_", 1)[0], profile)
        if len(label) != profile.label_length or any(ch not in allowed for ch in label):
            raise ValueError(
                f"invalid label {label!r} in {path.name} "
                f"(expected {profile.label_length} characters from profile charset)"
            )
        samples.append((path, label))
    if not samples:
        raise ValueError(
            f"no labeled samples found in {data_dir} (expected <label>_<suffix>.png)"
        )
    return samples


def split_samples(samples: list[tuple[Path, str]]) -> dict[str, list[tuple[Path, str]]]:
    parts: dict[str, list[tuple[Path, str]]] = {"train": [], "val": [], "test": []}
    for path, label in samples:
        suffix = path.stem.split("_", 1)[1] if "_" in path.stem else path.stem
        bucket = int(hashlib.sha256(suffix.encode()).hexdigest()[:8], 16) % 10
        if bucket == 9:
            parts["test"].append((path, label))
        elif bucket == 8:
            parts["val"].append((path, label))
        else:
            parts["train"].append((path, label))
    # 极小数据集时仍保证验证/测试集非空，且训练集至少保留一个样本。
    for name in ("test", "val"):
        if not parts[name] and len(parts["train"]) > 1:
            parts[name].append(parts["train"].pop())
    if not parts["train"]:
        raise ValueError(
            "need at least 3 labeled samples to create train/validation/test splits"
        )
    return parts


@torch.no_grad()
def greedy_decode(log_probs: torch.Tensor, classes: str) -> list[tuple[str, float]]:
    """CTC 贪心解码；返回每个样本的 (文本, 最弱字符概率)。"""
    argmax = log_probs.argmax(dim=2)
    results: list[tuple[str, float]] = []
    for b in range(log_probs.shape[1]):
        prev = 0
        chars: list[str] = []
        conf = 1.0
        for t in range(log_probs.shape[0]):
            k = int(argmax[t, b])
            if k != 0 and k != prev:
                chars.append(classes[k])
                conf = min(conf, float(torch.exp(log_probs[t, b, k])))
            prev = k
        results.append(("".join(chars), conf))
    return results


def _log_add(a: float, b: float) -> float:
    if a == float("-inf"):
        return b
    if b == float("-inf"):
        return a
    if a < b:
        a, b = b, a
    return a + math.log1p(math.exp(b - a))


@torch.no_grad()
def decode_fixed_length(
    log_probs: torch.Tensor,
    classes: str,
    target_length: int,
    beam_width: int = 64,
) -> list[tuple[str, float]]:
    """CTC 前缀束搜索，长度约束为 label_length。

    返回每个样本的 (文本, 该前缀的 CTC 概率质量)。固定验证码长度时，束搜索
    不会像贪心解码那样因多出一个字符或漏掉一个字符而直接输出错长度答案。
    """
    neg_inf = float("-inf")
    results: list[tuple[str, float]] = []
    for b in range(log_probs.shape[1]):
        beams: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, neg_inf)}
        for t in range(log_probs.shape[0]):
            row = log_probs[t, b].detach().cpu().tolist()
            nxt: dict[tuple[int, ...], tuple[float, float]] = {}
            for prefix, (p_blank, p_nonblank) in beams.items():
                total = _log_add(p_blank, p_nonblank)
                ob, on = nxt.get(prefix, (neg_inf, neg_inf))
                nxt[prefix] = (_log_add(ob, total + float(row[0])), on)
                last = prefix[-1] if prefix else None
                for k in range(1, len(classes)):
                    p = float(row[k])
                    if p == neg_inf:
                        continue
                    if last is not None and k == last:
                        ob, on = nxt.get(prefix, (neg_inf, neg_inf))
                        nxt[prefix] = (ob, _log_add(on, p_nonblank + p))
                        if len(prefix) < target_length:
                            ext = prefix + (k,)
                            ob2, on2 = nxt.get(ext, (neg_inf, neg_inf))
                            nxt[ext] = (ob2, _log_add(on2, p_blank + p))
                    elif len(prefix) < target_length:
                        ext = prefix + (k,)
                        ob2, on2 = nxt.get(ext, (neg_inf, neg_inf))
                        nxt[ext] = (ob2, _log_add(on2, total + p))
            if len(nxt) > beam_width:
                ranked = sorted(
                    ((_log_add(pb, pnb), pref) for pref, (pb, pnb) in nxt.items()),
                    reverse=True,
                )[:beam_width]
                beams = {pref: nxt[pref] for _, pref in ranked}
            else:
                beams = nxt
        best_text = ""
        best_score = neg_inf
        for prefix, (p_blank, p_nonblank) in beams.items():
            if len(prefix) != target_length:
                continue
            score = _log_add(p_blank, p_nonblank)
            text = "".join(classes[k] for k in prefix)
            if score > best_score or (score == best_score and text < best_text):
                best_score = score
                best_text = text
        confidence = math.exp(best_score) if best_text else 0.0
        results.append((best_text, min(1.0, max(0.0, confidence))))
    return results


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


@torch.no_grad()
def evaluate(
    model: nn.Module, loader: DataLoader, criterion, profile: Profile
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    exact = 0
    total = 0
    distance = 0
    total_chars = 0
    for x, y, labels in loader:
        out = model(x)
        input_lengths = torch.full((x.size(0),), out.size(0), dtype=torch.long)
        target_lengths = torch.full((y.size(0),), y.size(1), dtype=torch.long)
        total_loss += float(criterion(out, y, input_lengths, target_lengths)) * x.size(
            0
        )
        for (pred, _), truth in zip(
            decode_fixed_length(out, profile.classes, profile.label_length), labels
        ):
            exact += int(pred == truth)
            distance += edit_distance(pred, truth)
            total_chars += len(truth)
            total += 1
    return {
        "loss": total_loss / max(total, 1),
        "exact": exact / max(total, 1),
        "char_acc": 1 - distance / max(total_chars, 1),
        "n": total,
    }


def fuse_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> tuple[np.ndarray, np.ndarray]:
    """把推理期的 BN 折叠进卷积权重，便于纯 Go 端直接做卷积。"""
    w = conv.weight.detach().clone()
    scale = bn.weight.detach() / torch.sqrt(bn.running_var.detach() + bn.eps)
    w = w * scale.reshape(-1, 1, 1, 1)
    b = (conv.bias.detach() - bn.running_mean.detach()) * scale + bn.bias.detach()
    return w.cpu().numpy().astype("<f4"), b.cpu().numpy().astype("<f4")


def export_binary(model: nn.Module, profile: Profile, out_path: Path) -> None:
    """导出固定布局的权重包：魔数 + 头部 + 类别表 + 卷积层 + 序列头 + 分类头。

    ``linear`` 架构在四个融合卷积之后直接跟线性分类头；``crnn_conv`` 架构还会
    导出 LayerNorm 与深度可分离残差 Conv1d 的参数，顺序与 Go 端严格一致。
    """
    model.eval()
    chunks: list[np.ndarray] = []
    for conv, bn in (
        (model.conv1, model.bn1),
        (model.conv2, model.bn2),
        (model.conv3, model.bn3),
        (model.conv4, model.bn4),
    ):
        w, b = fuse_conv_bn(conv, bn)
        chunks.extend([w.ravel(), b.ravel()])
    blocks = []
    if isinstance(model, CRNNConv):
        blocks = [model.block]
    elif isinstance(model, CRNNConv2):
        blocks = [model.block1, model.block2]
    if blocks:
        chunks.extend(
            [
                model.norm.weight.detach().cpu().numpy().astype("<f4").ravel(),
                model.norm.bias.detach().cpu().numpy().astype("<f4").ravel(),
            ]
        )
        for block in blocks:
            chunks.extend(
                [
                    block.depthwise.weight.detach().cpu().numpy().astype("<f4").ravel(),
                    block.depthwise.bias.detach().cpu().numpy().astype("<f4").ravel(),
                    block.pointwise.weight.detach().cpu().numpy().astype("<f4").ravel(),
                    block.pointwise.bias.detach().cpu().numpy().astype("<f4").ravel(),
                ]
            )
    chunks.append(model.fc.weight.detach().cpu().numpy().astype("<f4").ravel())
    chunks.append(model.fc.bias.detach().cpu().numpy().astype("<f4").ravel())
    payload = b"".join(chunk.tobytes() for chunk in chunks)
    num_floats = len(payload) // 4
    header = (
        profile.export_magic
        + struct.pack(
            "<IIII",
            len(profile.classes),
            profile.image_width,
            profile.image_height,
            num_floats,
        )
        + profile.classes.encode("ascii")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(header + payload)
    print(
        f"exported {out_path} ({num_floats} float32 weights, {out_path.stat().st_size} bytes)"
    )


def export_parity(
    model: nn.Module,
    profile: Profile,
    test_samples: list[tuple[Path, str]],
    parity_dir: Path,
    count: int = 2,
) -> None:
    """导出少量测试向量，供其他语言的推理实现核对 logits。"""
    if not test_samples:
        print("no test samples; skipping parity export")
        return
    parity_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    model.eval()
    for i, (path, label) in enumerate(test_samples[:count]):
        arr = preprocess_file(path, profile)
        x = torch.from_numpy(arr.astype(np.float32) / 255.0).unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            logits = model(x).squeeze(1).cpu().numpy()
        image_name = f"parity_{i}.png"
        shutil.copyfile(path, parity_dir / image_name)
        entries.append(
            {"image": image_name, "answer": label, "logits": logits.tolist()}
        )
    arch = "linear"
    if isinstance(model, CRNNConv2):
        arch = "crnn_conv2"
    elif isinstance(model, CRNNConv):
        arch = "crnn_conv"
    payload = {
        "arch": arch,
        "image_width": profile.image_width,
        "image_height": profile.image_height,
        "classes": profile.classes,
        "cases": entries,
    }
    (parity_dir / "parity.json").write_text(
        json.dumps(payload) + "\n", encoding="utf-8"
    )
    print(f"exported {len(entries)} parity cases to {parity_dir}")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_conv_weights(model: nn.Module, checkpoint_path: Path) -> int:
    """从已有 CRNN 检查点加载 conv/bn 权重做热启动，不加载分类头。"""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    source = (
        checkpoint.get("state_dict", checkpoint)
        if isinstance(checkpoint, dict)
        else checkpoint
    )
    own = model.state_dict()
    loaded = 0
    for key, value in own.items():
        if (
            key.startswith(("conv", "bn"))
            and key in source
            and tuple(source[key].shape) == tuple(value.shape)
        ):
            own[key] = source[key]
            loaded += 1
    model.load_state_dict(own)
    return loaded


def dataset_fingerprint(samples: list[tuple[Path, str]]) -> str:
    """对有序的 (标注, 图像内容哈希) 列表计算稳定指纹，用于模型溯源。"""
    digest = hashlib.sha256()
    for path, label in sorted(samples, key=lambda item: item[0].name):
        digest.update(label.encode("ascii"))
        digest.update(b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def write_metrics(
    args: argparse.Namespace,
    profile: Profile,
    samples,
    parts,
    test,
    all_metrics,
    best_score,
    epochs_run,
    started,
    arch,
    dropout,
) -> None:
    """把训练指标写到调用方指定的路径；不包含任何站点或数据集名称。"""
    if args.metrics is None:
        return
    metrics = {
        "label_count": len(samples),
        "splits": {name: len(items) for name, items in parts.items()},
        "dataset_sha256": dataset_fingerprint(samples),
        "classes": profile.classes,
        "image_width": profile.image_width,
        "image_height": profile.image_height,
        "arch": arch,
        "dropout": dropout,
        "seed": args.seed,
        "epochs_requested": args.epochs,
        "epochs_run": epochs_run,
        "best_val_exact": best_score[0],
        "best_val_loss": -best_score[1],
        "test": test,
        "all_labeled": all_metrics,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "duration_seconds": round(time.time() - started, 3),
        "export_sha256": hashlib.sha256(args.export.read_bytes()).hexdigest(),
    }
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    args.metrics.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"wrote metrics to {args.metrics}")


def train(args: argparse.Namespace) -> int:
    profile = Profile.load(args.profile)
    set_seed(args.seed)
    if args.threads > 0:
        torch.set_num_threads(args.threads)

    excluded: set[str] = set()
    if args.exclude_hashes is not None:
        excluded = {
            line.strip()
            for line in args.exclude_hashes.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
    samples = load_samples(args.data, profile, excluded)
    parts = split_samples(samples)
    print(
        f"samples={len(samples)} train={len(parts['train'])} val={len(parts['val'])} test={len(parts['test'])}"
    )
    arch = args.arch or profile.arch
    if arch not in SUPPORTED_ARCHS:
        raise ValueError(f"unsupported arch: {arch}")
    dropout = profile.dropout if args.dropout is None else args.dropout
    if not 0.0 <= dropout < 1.0:
        raise ValueError("--dropout must be in [0, 1)")
    print(
        f"profile classes={len(profile.classes)} input={profile.image_height}x{profile.image_width} "
        f"label_length={profile.label_length} arch={arch} dropout={dropout}"
    )

    train_ds = LabeledCaptchaDataset(parts["train"], profile, augment=True)
    val_ds = LabeledCaptchaDataset(parts["val"], profile, augment=False)
    test_ds = LabeledCaptchaDataset(parts["test"], profile, augment=False)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, generator=generator
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    if arch == "crnn_conv2":
        model = CRNNConv2(
            len(profile.classes), dropout=dropout, image_height=profile.image_height
        )
    elif arch == "crnn_conv":
        model = CRNNConv(
            len(profile.classes), dropout=dropout, image_height=profile.image_height
        )
    else:
        model = CRNN(
            len(profile.classes), dropout=dropout, image_height=profile.image_height
        )
    if args.pretrained_conv is not None:
        loaded = load_conv_weights(model, args.pretrained_conv)
        print(f"warm-started {loaded} conv/bn tensors from {args.pretrained_conv}")
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=max(10, args.patience // 3),
        min_lr=1e-5,
    )

    checkpoint_path = args.checkpoint
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    best_score = (-1.0, float("-inf"))
    stale = 0
    started = time.time()

    epochs_run = 0
    for epoch in range(1, args.epochs + 1):
        epochs_run = epoch
        model.train()
        running_loss = 0.0
        seen = 0
        for x, y, _ in train_loader:
            optimizer.zero_grad(set_to_none=True)
            out = model(x)
            input_lengths = torch.full((x.size(0),), out.size(0), dtype=torch.long)
            target_lengths = torch.full((y.size(0),), y.size(1), dtype=torch.long)
            loss = criterion(out, y, input_lengths, target_lengths)
            if not torch.isfinite(loss):
                print(f"epoch {epoch}: non-finite loss, stopping")
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            running_loss += float(loss.detach()) * x.size(0)
            seen += x.size(0)
        train_loss = running_loss / max(seen, 1)
        val = evaluate(model, val_loader, criterion, profile)
        scheduler.step(val["loss"])

        score = (val["exact"], -val["loss"])
        if score > best_score:
            best_score = score
            stale = 0
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "classes": profile.classes,
                    "arch": arch,
                    "dropout": dropout,
                    "img_w": profile.image_width,
                    "img_h": profile.image_height,
                },
                checkpoint_path,
            )
        else:
            stale += 1

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            lr = optimizer.param_groups[0]["lr"]
            print(
                f"epoch {epoch:3d}/{args.epochs} train_loss={train_loss:.4f} val_loss={val['loss']:.4f} "
                f"val_exact={val['exact']:.3f} val_char={val['char_acc']:.3f} lr={lr:.5f} "
                f"elapsed={time.time() - started:.1f}s"
            )
        if stale >= args.patience:
            print(
                f"early stopping at epoch {epoch}; best val exact={best_score[0]:.3f} loss={-best_score[1]:.4f}"
            )
            break

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    test = evaluate(model, test_loader, criterion, profile)
    print(
        f"TEST n={test['n']} exact={test['exact']:.3f} char_acc={test['char_acc']:.3f} loss={test['loss']:.4f}"
    )
    all_loader = DataLoader(
        LabeledCaptchaDataset(samples, profile, augment=False),
        batch_size=args.batch_size,
        shuffle=False,
    )
    all_metrics = evaluate(model, all_loader, criterion, profile)
    print(
        f"ALL-LABELED (diagnostic, includes training data) exact={all_metrics['exact']:.3f} char_acc={all_metrics['char_acc']:.3f}"
    )

    export_binary(model, profile, args.export)
    if args.parity_dir is not None:
        export_parity(model, profile, parts["test"], args.parity_dir)
    write_metrics(
        args,
        profile,
        samples,
        parts,
        test,
        all_metrics,
        best_score,
        epochs_run,
        started,
        arch,
        dropout,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Profile-driven linear CRNN/CTC trainer and weight exporter"
    )
    parser.add_argument(
        "--profile",
        type=Path,
        required=True,
        help="JSON profile with charset, label length, image size, preprocessing",
    )
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="directory of <label>_<suffix>.png samples",
    )
    parser.add_argument(
        "--export", type=Path, required=True, help="output weight bundle path"
    )
    parser.add_argument(
        "--parity-dir",
        type=Path,
        default=None,
        help="optional directory for test vectors for another-language inference parity",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("runs/generic_crnn_best.pt"),
        help="best checkpoint output path",
    )
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--arch",
        choices=SUPPORTED_ARCHS,
        default=None,
        help="override the profile architecture",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=None,
        help="override the profile dropout",
    )
    parser.add_argument(
        "--metrics",
        type=Path,
        default=None,
        help="optional JSON path for training metrics and dataset fingerprint",
    )
    parser.add_argument(
        "--exclude-hashes",
        type=Path,
        default=None,
        help="optional text file of sample suffix hashes to hold out from training",
    )
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument(
        "--pretrained-conv",
        type=Path,
        default=None,
        help="optional CRNN checkpoint whose conv/bn layers warm-start training",
    )
    return parser


def run(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return train(args)


def main() -> int:
    return run()


if __name__ == "__main__":
    raise SystemExit(main())
