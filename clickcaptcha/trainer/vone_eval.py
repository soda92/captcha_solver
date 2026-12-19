"""VONE 文本验证码评估、编辑距离与塌缩诊断。"""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from solver.ml_solver import CRNN, ctc_prefix_beam_decode

from .vone_data import VoneDataset, collate, decode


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
