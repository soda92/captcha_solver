"""Train the glyph embedder on synthetic triplets and evaluate on real labels.

    uv sync --group train
    uv run --group train python -m clickcaptcha.trainer.train --steps 800

The synthetic generator learns "same glyph under rotation/scale/background" from
caption-like anchors and scene-like positives. Evaluation is the honest part:
for each real labeled image, the three caption glyphs must match their own
clicked scene patch among the three (no detector involved).
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import optim

from clickcaptcha.labeler.config import default_samples
from clickcaptcha.labeler.store import load_index

from .model import Embedder, triplet_loss
from .real_data import load_real_samples, pixel_baseline, three_way_accuracy
from .synth import Backgrounds, SyntheticTriplets
from .vocab import CHARS


def default_model_path() -> Path:
    return Path(__file__).resolve().parent.parent / "models" / "embedder.pt"


def sample_images(samples_root: Path, provider: str) -> list[Path]:
    paths = []
    for entry in load_index(samples_root, provider):
        if entry.get("_file"):
            paths.append(Path(entry["_file"]))
    return paths


def evaluate(model: Embedder, samples: list[dict]) -> dict:
    model.eval()
    raw_anchor_accuracy = 0.0
    raw_exact = 0.0
    model_anchor_accuracy = 0.0
    model_exact = 0.0
    with torch.no_grad():
        for sample in samples:
            anchors = np.stack([a[None, :, :] for a in sample["anchors"]])
            scenes = np.stack([s[None, :, :] for s in sample["scenes"]])
            anchor_emb = model(torch.from_numpy(anchors).float()).numpy()
            scene_emb = model(torch.from_numpy(scenes).float()).numpy()
            accuracy, exact = three_way_accuracy(anchor_emb, scene_emb)
            model_anchor_accuracy += accuracy
            model_exact += exact
            baseline_accuracy, baseline_exact = pixel_baseline(sample)
            raw_anchor_accuracy += baseline_accuracy
            raw_exact += baseline_exact
    count = max(1, len(samples))
    return {
        "images": len(samples),
        "model_point_accuracy": round(model_anchor_accuracy / count, 4),
        "model_exact": round(model_exact / count, 4),
        "pixel_point_accuracy": round(raw_anchor_accuracy / count, 4),
        "pixel_exact": round(raw_exact / count, 4),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--embedding-dim", type=int, default=128)
    parser.add_argument("--margin", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--samples", type=Path, default=default_samples())
    parser.add_argument("--provider", default="atrust")
    parser.add_argument("--out", type=Path, default=default_model_path())
    parser.add_argument("--no-eval", action="store_true")
    args = parser.parse_args(argv)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    images = sample_images(args.samples, args.provider)
    backgrounds = Backgrounds(images)
    triplets = SyntheticTriplets(CHARS, backgrounds, seed=args.seed)

    model = Embedder(args.embedding_dim)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    model.train()
    started = time.time()
    running = []
    for step in range(1, args.steps + 1):
        batch = [triplets.triplet() for _ in range(args.batch)]
        anchors = torch.from_numpy(
            np.stack([item[0][None, :, :] for item in batch])
        ).float()
        positives = torch.from_numpy(
            np.stack([item[1][None, :, :] for item in batch])
        ).float()
        negatives = torch.from_numpy(
            np.stack([item[2][None, :, :] for item in batch])
        ).float()
        loss = triplet_loss(
            model(anchors), model(positives), model(negatives), margin=args.margin
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        running.append(float(loss.item()))
        if step % 25 == 0 or step == args.steps:
            average = sum(running[-25:]) / len(running[-25:])
            print(
                f"step {step}/{args.steps} loss {average:.4f} "
                f"({time.time() - started:.1f}s)",
                flush=True,
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": model.state_dict(),
        "embedding_dim": args.embedding_dim,
        "chars": CHARS,
        "meta": {
            "steps": args.steps,
            "batch": args.batch,
            "margin": args.margin,
            "seed": args.seed,
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        },
    }
    torch.save(payload, args.out)
    print(f"saved {args.out}", flush=True)

    if not args.no_eval:
        samples = load_real_samples(args.samples, args.provider)
        if samples:
            metrics = evaluate(model, samples)
            print(json.dumps(metrics, indent=2), flush=True)
            meta_path = args.out.with_suffix(".json")
            meta_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        else:
            print("no usable real samples for evaluation", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
