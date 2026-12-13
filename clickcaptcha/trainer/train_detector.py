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

from clickcaptcha.detect import detect_glyphs
from clickcaptcha.labeler.config import default_samples
from clickcaptcha.labeler.store import load_index

from .detector import GlyphDetector
from .scene_synth import SceneBackgrounds, SceneSynth
from .train import sample_images
from .vocab import CHARS

DETECTOR_PATH = Path(__file__).resolve().parent.parent / "models" / "detector.pt"


def evaluate_detector(model: GlyphDetector, samples_root: Path, provider: str, threshold: float) -> dict:
    entries = [
        e
        for e in load_index(samples_root, provider)
        if (e.get("kind") or "click") == "click" and e.get("_file") and e.get("points")
    ]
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
    args = parser.parse_args(argv)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    backgrounds = SceneBackgrounds(sample_images(args.samples, args.provider), seed=args.seed)
    scenes = SceneSynth(CHARS, backgrounds, seed=args.seed)
    model = GlyphDetector()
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

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict()}, args.out)
    print(f"saved {args.out}", flush=True)
    metrics = evaluate_detector(model, args.samples, args.provider, args.threshold)
    print(json.dumps(metrics, indent=2), flush=True)
    args.out.with_suffix(".json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
