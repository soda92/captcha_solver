"""Train a CRNN solver for TopSec VONE text CAPTCHAs.

Samples come from the vpngui sample store (``captcha-samples/vone``, kind
``text``) or any directory laid out the same way. PHIS/EasyConnect captures are
deliberately not mixed in: their alphabet and font differ.

    uv run --no-dev python -m clickcaptcha.trainer.train_vone --epochs 60

The alphabet defaults to digits + ASCII letters (case-sensitive); override with
``--charset``. Labels containing other characters are skipped.
"""

from __future__ import annotations

import argparse
import json
import random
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
from solver.ml_solver import CRNN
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
        if index != 0 and index != previous:
            output.append(idx_to_char[index])
        previous = index
    return "".join(output)


class VoneDataset(Dataset):
    def __init__(self, entries: list[dict], charset: str, case_insensitive: bool = False):
        self.case_insensitive = case_insensitive
        self.util = ImgUtil()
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
                array = np.asarray(image, dtype=np.float32) / 255.0
            except Exception:  # noqa: BLE001 - unreadable sample
                skipped += 1
                continue
            self.items.append((torch.from_numpy(array)[None, :, :], target))
        self.skipped = skipped

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


def collate(batch):
    images = torch.stack([item[0] for item in batch])
    targets = [torch.tensor(item[1], dtype=torch.long) for item in batch]
    lengths = torch.tensor([len(t) for t in targets], dtype=torch.long)
    return images, torch.cat(targets), lengths


def load_vone_entries(samples_root: Path, provider: str) -> list[dict]:
    return [
        entry
        for entry in load_index(samples_root, provider)
        if entry.get("kind", "text") == "text"
        and entry.get("label")
        and entry.get("_file")
    ]


def evaluate(model: CRNN, dataset: VoneDataset, device) -> dict:
    if len(dataset) == 0:
        return {"images": 0, "exact": 0.0, "exact_insensitive": 0.0}
    model.eval()
    loader = DataLoader(dataset, batch_size=16, shuffle=False, collate_fn=collate)
    exact = 0
    insensitive = 0
    total = 0
    with torch.no_grad():
        for images, targets, lengths in loader:
            predictions = model(images.to(device))
            indices = predictions.argmax(dim=2).cpu().numpy()  # (T, B)
            position = 0
            for batch_index in range(images.size(0)):
                length = int(lengths[batch_index])
                target = targets[position : position + length].tolist()
                position += length
                expected = "".join(dataset.idx_to_char[i] for i in target)
                predicted = decode(indices[:, batch_index], dataset.idx_to_char)
                total += 1
                exact += int(predicted == expected)
                insensitive += int(predicted.upper() == expected.upper())
    return {
        "images": total,
        "exact": round(exact / max(1, total), 4),
        "exact_insensitive": round(insensitive / max(1, total), 4),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--samples", type=Path, default=default_samples())
    parser.add_argument("--provider", default="vone")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--charset", default="", help="override alphabet (default: digits + letters)")
    parser.add_argument(
        "--case-insensitive",
        action="store_true",
        help="uppercase labels and use digits+A-Z (VONE is likely case-insensitive)",
    )
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--out", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--export", action="store_true", help="also export ONNX next to the checkpoint")
    parser.add_argument("--cpu", action="store_true", help="force CPU")
    args = parser.parse_args(argv)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")

    if args.case_insensitive:
        charset = args.charset or (string.digits + string.ascii_uppercase)
    else:
        charset = args.charset or default_charset()
    entries = load_vone_entries(args.samples, args.provider)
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

    random.Random(args.seed).shuffle(entries)
    val_count = max(1, int(len(entries) * args.val_fraction))
    validation = VoneDataset(entries[:val_count], charset, args.case_insensitive)
    training = VoneDataset(entries[val_count:], charset, args.case_insensitive)
    print(
        f"training {len(training)} / validating {len(validation)} "
        f"(charset {len(training.classes)} classes, skipped {training.skipped + validation.skipped})",
        flush=True,
    )
    if len(training) == 0:
        return 1

    model = CRNN(len(training.classes)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    loader = DataLoader(
        training, batch_size=args.batch, shuffle=True, collate_fn=collate
    )
    best_state = None
    best_accuracy = -1.0
    started = time.time()
    for epoch in range(1, args.epochs + 1):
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
            optimizer.step()
            running += float(loss.item())
        metrics = evaluate(model, validation, device)
        print(
            f"epoch {epoch}/{args.epochs} loss {running / len(loader):.4f} "
            f"val exact {metrics['exact']:.2f} ({time.time() - started:.0f}s)",
            flush=True,
        )
        if metrics["exact"] > best_accuracy:
            best_accuracy = metrics["exact"]
            best_state = {
                key: value.detach().clone()
                for key, value in model.state_dict().items()
            }

    if best_state is not None:
        model.load_state_dict(best_state)
    metrics = evaluate(model, validation, device)
    metrics.update(
        {
            "train_images": len(training),
            "val_images": len(validation),
            "charset": charset,
            "epochs": args.epochs,
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "charset": charset,
            "classes": training.classes,
            "metrics": metrics,
        },
        args.out,
    )
    args.out.with_suffix(".json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)
    print(f"saved {args.out}", flush=True)

    if args.export:
        onnx_path = args.out.with_suffix(".onnx")
        model.eval()
        torch.onnx.export(
            model,
            torch.randn(1, 1, 32, 100),
            str(onnx_path),
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={"input": {0: "batch"}, "output": {1: "batch"}},
        )
        print(f"exported {onnx_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
