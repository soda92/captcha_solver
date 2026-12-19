"""在合成三元组上训练字形嵌入器，并在真实标注上评估。

    uv sync --group train
    uv run --group train python -m clickcaptcha.trainer.train --steps 800

合成数据生成器从类字幕锚点和类场景正样本中学习“同一字形在旋转/缩放/背景下”
的特征。评估部分保持真实：对每张真实标注图像，三个字幕字形必须能在三者中
匹配到各自被点击的场景图像块（不涉及检测器）。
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

from clickcaptcha.atrust.evaluation import _val_member
from clickcaptcha.labeler.config import default_samples
from clickcaptcha.labeler.store import load_index

from .model import Embedder, triplet_loss
from .real_data import RealPairs, load_real_samples, pixel_baseline, three_way_accuracy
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
    parser.add_argument("--init", type=Path, help="start from a checkpoint")
    parser.add_argument(
        "--real-steps", type=int, default=0, help="fine-tune steps on real pairs"
    )
    parser.add_argument("--real-lr", type=float, default=2e-4)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--background-negatives", action="store_true")
    parser.add_argument(
        "--curve-aug",
        action="store_true",
        help="apply mild nonlinear curve/shear augmentation to scene crops",
    )
    parser.add_argument(
        "--hard-negatives",
        action="store_true",
        help="mine hardest same-image glyphs as negatives during fine-tuning",
    )
    parser.add_argument("--hard-negative-prob", type=float, default=0.7)
    parser.add_argument(
        "--edited-weight",
        type=float,
        default=1.0,
        help="sampling weight for samples with edited suggestion outcome",
    )
    parser.add_argument(
        "--holdout-pipeline-val",
        action="store_true",
        help="exclude pipeline hash-validation images from embedder train/val",
    )
    parser.add_argument("--no-eval", action="store_true")
    args = parser.parse_args(argv)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    images = sample_images(args.samples, args.provider)
    backgrounds = Backgrounds(images)
    background_patches: list[np.ndarray] = []
    for path in images[:120]:
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        photo = gray[: int(gray.shape[0] * 0.82), :]
        for _ in range(3):
            if photo.shape[0] <= 44 or photo.shape[1] <= 44:
                break
            x = random.randint(0, photo.shape[1] - 44)
            y = random.randint(0, photo.shape[0] - 44)
            patch = cv2.resize(
                photo[y : y + 44, x : x + 44], (32, 32), interpolation=cv2.INTER_AREA
            )
            background_patches.append(patch.astype(np.float32) / 255.0)
    triplets = SyntheticTriplets(CHARS, backgrounds, seed=args.seed)

    model = Embedder(args.embedding_dim)
    if args.init:
        checkpoint = torch.load(args.init, map_location="cpu")
        model.load_state_dict(checkpoint["state_dict"])
        print(f"initialised from {args.init}", flush=True)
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

    real_metrics = {}
    if args.real_steps > 0:
        detector = None
        detector_path = (
            Path(__file__).resolve().parent.parent / "models" / "detector_ft.pt"
        )
        if detector_path.is_file():
            try:
                from clickcaptcha.detect import load_detector

                detector = load_detector(detector_path)
                print(f"aligning real positives to {detector_path.name}", flush=True)
            except Exception:  # noqa: BLE001 - 可选的对齐处理
                detector = None
        real_samples = load_real_samples(args.samples, args.provider, detector=detector)
        if len(real_samples) < 5:
            print("not enough real samples for fine-tuning", flush=True)
        else:
            pool = list(real_samples)
            held_out = 0
            if args.holdout_pipeline_val:
                withheld = [
                    sample
                    for sample in real_samples
                    if sample.get("sha")
                    and _val_member(
                        {"image_sha256": sample["sha"]}, args.val_fraction
                    )
                ]
                held_out = len(withheld)
                withheld_ids = {id(sample) for sample in withheld}
                pool = [
                    sample
                    for sample in real_samples
                    if id(sample) not in withheld_ids
                ]
            shuffled = list(pool)
            random.Random(args.seed).shuffle(shuffled)
            val_count = max(1, int(len(shuffled) * args.val_fraction))
            validation = shuffled[:val_count]
            training = shuffled[val_count:]
            print(
                f"fine-tuning on {len(training)} images, validating on "
                f"{len(validation)}"
                + (
                    f" (held out {held_out} pipeline-val images)"
                    if args.holdout_pipeline_val
                    else ""
                ),
                flush=True,
            )
            sample_weights = None
            if args.edited_weight != 1.0:
                sample_weights = [
                    args.edited_weight if sample.get("edited") else 1.0
                    for sample in training
                ]
            pairs = RealPairs(
                training,
                seed=args.seed,
                backgrounds=background_patches,
                background_prob=0.35 if args.background_negatives else 0.0,
                curve_aug=args.curve_aug,
                hard_negative_prob=(
                    args.hard_negative_prob if args.hard_negatives else 0.0
                ),
                sample_weights=sample_weights,
            )
            if args.hard_negatives:
                pairs.refresh_hard_negatives(model)
            fine_optimizer = optim.Adam(model.parameters(), lr=args.real_lr)
            best_state = None
            best_accuracy = -1.0
            for step in range(1, args.real_steps + 1):
                batch = [pairs.triplet() for _ in range(args.batch)]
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
                    model(anchors),
                    model(positives),
                    model(negatives),
                    margin=args.margin,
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
                    current = evaluate(model, validation)
                    if current["model_point_accuracy"] > best_accuracy:
                        best_accuracy = current["model_point_accuracy"]
                        best_state = {
                            key: value.detach().clone()
                            for key, value in model.state_dict().items()
                        }
                    print(
                        f"  val point accuracy {current['model_point_accuracy']:.3f} "
                        f"(best {best_accuracy:.3f})",
                        flush=True,
                    )
                    if args.hard_negatives:
                        pairs.refresh_hard_negatives(model)
            if best_state is not None:
                model.load_state_dict(best_state)
            real_metrics = {
                "train_images": len(training),
                "val_images": len(validation),
                "val": evaluate(model, validation),
                "train": evaluate(model, training),
            }
            print(json.dumps(real_metrics, indent=2), flush=True)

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
            "curve_aug": bool(args.curve_aug),
            "hard_negatives": bool(args.hard_negatives),
            "hard_negative_prob": args.hard_negative_prob,
            "edited_weight": args.edited_weight,
            "background_negatives": bool(args.background_negatives),
            "holdout_pipeline_val": bool(args.holdout_pipeline_val),
            "real": real_metrics,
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
