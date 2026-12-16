"""Train the synthetic glyph detector and measure recall on real labels.

uv run --no-dev python -m clickcaptcha.trainer.train_detector --steps 600
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import optim

from clickcaptcha.detect import HEIGHT, PHOTO_RATIO, WIDTH, detect_glyphs
from clickcaptcha.labeler.config import default_samples
from clickcaptcha.labeler.store import load_index

from .detector import GlyphDetector
from .scene_synth import SceneBackgrounds, SceneSynth
from .train import sample_images
from .vocab import CHARS

DETECTOR_PATH = Path(__file__).resolve().parent.parent / "models" / "detector.pt"


def load_entries(samples_root: Path, provider: str) -> list[dict]:
    return [
        e
        for e in load_index(samples_root, provider)
        if (e.get("kind") or "click") == "click" and e.get("_file") and e.get("points")
    ]


def evaluate_entries(
    model: GlyphDetector, entries: list[dict], threshold: float
) -> dict:
    hits = 0
    total = 0
    counts = []
    for entry in entries:
        gray = cv2.imread(str(entry["_file"]), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        centers = detect_glyphs(model, gray, threshold=threshold)
        counts.append(len(centers))
        for x, y in entry["points"]:
            total += 1
            if any((x - cx) ** 2 + (y - cy) ** 2 <= 20**2 for cx, cy, _ in centers):
                hits += 1
    return {
        "images": len(entries),
        "recall": round(hits / max(1, total), 4),
        "candidates_avg": round(float(np.mean(counts)) if counts else 0, 2),
        "candidates_max": int(max(counts)) if counts else 0,
    }


def evaluate_detector(
    model: GlyphDetector, samples_root: Path, provider: str, threshold: float
) -> dict:
    return evaluate_entries(model, load_entries(samples_root, provider), threshold)


def real_target(
    gray: np.ndarray, points: list, flip: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Photo crop resized to the detector input plus center heatmap."""
    photo = gray[: int(gray.shape[0] * PHOTO_RATIO), :]
    height, width = photo.shape
    image = cv2.resize(photo, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    heatmap = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
    scale_x = WIDTH / width
    scale_y = HEIGHT / height
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH]
    for x, y in points:
        if flip:
            x = width - 1 - x
        cx = x * scale_x
        cy = y * scale_y
        sigma = 4.0
        heatmap += np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma * sigma))
    heatmap = np.clip(heatmap, 0, 1)
    if flip:
        image = np.ascontiguousarray(image[:, ::-1])
    return image.astype(np.float32) / 255.0, heatmap


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--samples", type=Path, default=default_samples())
    parser.add_argument("--provider", default="atrust")
    parser.add_argument("--out", type=Path, default=DETECTOR_PATH)
    parser.add_argument("--threshold", type=float, default=0.30)
    parser.add_argument("--init", type=Path, help="start from a detector checkpoint")
    parser.add_argument(
        "--real-steps", type=int, default=0, help="fine-tune steps on real clicks"
    )
    parser.add_argument("--real-lr", type=float, default=1e-4)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--eval-every", type=int, default=50)
    args = parser.parse_args(argv)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    backgrounds = SceneBackgrounds(
        sample_images(args.samples, args.provider), seed=args.seed
    )
    scenes = SceneSynth(CHARS, backgrounds, seed=args.seed)
    model = GlyphDetector()
    if args.init:
        checkpoint = torch.load(args.init, map_location="cpu")
        model.load_state_dict(checkpoint["state_dict"])
        print(f"initialised from {args.init}", flush=True)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = torch.nn.MSELoss()
    model.train()
    started = time.time()
    running = []
    for step in range(1, args.steps + 1):
        batch = [scenes.sample() for _ in range(args.batch)]
        images = torch.from_numpy(np.stack([b[0][None, :, :] for b in batch])).float()
        targets = torch.from_numpy(np.stack([b[1][None, :, :] for b in batch])).float()
        prediction = model(images)
        loss = loss_fn(prediction, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        running.append(float(loss.item()))
        if step % 25 == 0 or step == args.steps:
            print(
                f"step {step}/{args.steps} loss {sum(running[-25:]) / len(running[-25:]):.4f} "
                f"({time.time() - started:.1f}s)",
                flush=True,
            )

    real_metrics = {}
    if args.real_steps > 0:
        entries = load_entries(args.samples, args.provider)
        shuffled = list(entries)
        random.Random(args.seed).shuffle(shuffled)
        val_count = max(1, int(len(shuffled) * args.val_fraction))
        validation = shuffled[:val_count]
        training = shuffled[val_count:]
        print(
            f"fine-tuning detector on {len(training)} images, validating on {len(validation)}",
            flush=True,
        )
        fine_optimizer = optim.Adam(model.parameters(), lr=args.real_lr)
        best_state = None
        best_recall = -1.0
        for step in range(1, args.real_steps + 1):
            entry = random.choice(training)
            gray = cv2.imread(str(entry["_file"]), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                continue
            flip = random.random() < 0.5
            image, target = real_target(gray, entry["points"], flip)
            prediction = model(torch.from_numpy(image[None, None, :, :]).float())
            loss = loss_fn(
                prediction, torch.from_numpy(target[None, None, :, :]).float()
            )
            fine_optimizer.zero_grad()
            loss.backward()
            fine_optimizer.step()
            if step % 25 == 0 or step == args.real_steps:
                print(
                    f"real step {step}/{args.real_steps} loss {float(loss):.4f}",
                    flush=True,
                )
            if step % args.eval_every == 0 or step == args.real_steps:
                current = evaluate_entries(model, validation, args.threshold)
                if current["recall"] > best_recall:
                    best_recall = current["recall"]
                    best_state = {
                        key: value.detach().clone()
                        for key, value in model.state_dict().items()
                    }
                print(
                    f"  val recall {current['recall']:.3f} "
                    f"@ {current['candidates_avg']} candidates (best {best_recall:.3f})",
                    flush=True,
                )
        if best_state is not None:
            model.load_state_dict(best_state)
        real_metrics = {
            "train_images": len(training),
            "val_images": len(validation),
            "val": evaluate_entries(model, validation, args.threshold),
            "train": evaluate_entries(model, training, args.threshold),
        }
        print(json.dumps(real_metrics, indent=2), flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict()}, args.out)
    print(f"saved {args.out}", flush=True)
    metrics = evaluate_detector(model, args.samples, args.provider, args.threshold)
    metrics["real"] = real_metrics
    print(json.dumps(metrics, indent=2), flush=True)
    args.out.with_suffix(".json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
