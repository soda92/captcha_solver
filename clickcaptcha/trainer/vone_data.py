"""VONE 文本验证码数据集、增强与样本索引加载。"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from clickcaptcha.labeler.store import load_index
from solver.utils import ImgUtil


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
