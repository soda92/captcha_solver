"""End-to-end click solver: heatmap detector + embedding assignment.

    python -m clickcaptcha.embed_solver --detector ... --embedder ... \
        --evaluate --tolerance 20
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import cv2
import numpy as np
import torch

from clickcaptcha.detect import detect_glyphs, load_detector
from clickcaptcha.labeler.config import default_samples
from clickcaptcha.labeler.store import load_index
from clickcaptcha.solver import caption_start, caption_templates
from clickcaptcha.trainer.model import Embedder
from clickcaptcha.trainer.real_data import _caption_crop, _scene_crop
from clickcaptcha.trainer.train import default_model_path


def load_embedder(path: Path | str) -> Embedder:
    checkpoint = torch.load(path, map_location="cpu")
    model = Embedder(checkpoint.get("embedding_dim", 128))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


def _candidate_crop(gray: np.ndarray, center: tuple[int, int]) -> np.ndarray:
    return _scene_crop(gray, [center[0], center[1]])


def _embed(model: Embedder, patches: list[np.ndarray]) -> np.ndarray:
    tensor = torch.from_numpy(np.stack([p[None, :, :] for p in patches])).float()
    with torch.no_grad():
        return model(tensor).numpy()


def solve_image(
    gray: np.ndarray,
    embedder: Embedder,
    detector,
    threshold: float = 0.30,
    max_candidates: int = 14,
    candidate_limit: int = 0,
    detector_weight: float = 0.0,
    shift_radius: int = 0,
) -> dict:
    start = caption_start(gray)
    _, glyph_boxes = caption_templates(gray, start)
    if len(glyph_boxes) != 3:
        raise ValueError(f"expected 3 caption glyphs, got {len(glyph_boxes)}")
    anchors = [_caption_crop(gray, start, box) for box in glyph_boxes]
    centers = detect_glyphs(
        detector, gray, threshold=threshold, max_peaks=max_candidates
    )
    if len(centers) < 3:
        raise ValueError(f"detector found only {len(centers)} candidates")
    anchor_emb = _embed(embedder, anchors)
    if shift_radius > 0:
        shifts = list(range(-shift_radius, shift_radius + 1, shift_radius))
        columns = []
        for x, y, _ in centers:
            patches = [
                _candidate_crop(gray, (x + dx, y + dy))
                for dx in shifts
                for dy in shifts
            ]
            columns.append(_embed(embedder, patches).mean(axis=0))
        candidate_emb = np.stack(columns)
    else:
        candidates = [_candidate_crop(gray, (x, y)) for x, y, _ in centers]
        candidate_emb = _embed(embedder, candidates)
    similarity = anchor_emb @ candidate_emb.T

    indices = list(range(len(centers)))
    if candidate_limit and len(indices) > candidate_limit:
        # Rank by the best similarity any anchor has to the candidate.
        best_per_candidate = similarity.max(axis=0)
        indices = sorted(indices, key=lambda i: -best_per_candidate[i])[
            :candidate_limit
        ]

    best_score = -2.0
    best = None
    for choice in itertools.permutations(indices, 3):
        score = sum(
            similarity[i, choice[i]] + detector_weight * centers[choice[i]][2]
            for i in range(3)
        )
        if score > best_score:
            best_score = score
            best = choice
    assert best is not None
    points = [[centers[index][0], centers[index][1]] for index in best]
    confidence = min(similarity[i, best[i]] for i in range(3))
    return {
        "coordinates": points,
        "confidence": round(float(confidence), 3),
        "candidates": len(centers),
    }


def evaluate(
    samples_root: Path,
    provider: str,
    embedder: Embedder,
    detector,
    threshold: float,
    tolerance: float,
    candidate_limit: int = 0,
    detector_weight: float = 0.0,
    shift_radius: int = 0,
) -> dict:
    entries = [
        e
        for e in load_index(samples_root, provider)
        if (e.get("kind") or "click") == "click" and e.get("_file") and e.get("points")
    ]
    exact = 0
    total = 0
    errors = []
    failures = 0
    for entry in entries:
        gray = cv2.imread(str(entry["_file"]), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        total += 1
        try:
            result = solve_image(
                gray,
                embedder,
                detector,
                threshold=threshold,
                candidate_limit=candidate_limit,
                detector_weight=detector_weight,
                shift_radius=shift_radius,
            )
        except Exception:  # noqa: BLE001 - detector/parser failure
            failures += 1
            continue
        expected = entry["points"]
        distances = [
            float(np.hypot(p[0] - q[0], p[1] - q[1]))
            for p, q in zip(result["coordinates"], expected)
        ]
        errors.extend(distances)
        if len(distances) == len(expected) and all(d <= tolerance for d in distances):
            exact += 1
    return {
        "images": total,
        "exact": exact,
        "exact_rate": round(exact / max(1, total), 4),
        "failures": failures,
        "mean_error": round(float(np.mean(errors)) if errors else 0.0, 1),
        "median_error": round(float(np.median(errors)) if errors else 0.0, 1),
        "tolerance_px": tolerance,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--embedder",
        type=Path,
        default=default_model_path().with_name("embedder_ft.pt"),
    )
    parser.add_argument(
        "--detector", type=Path, default=default_model_path().with_name("detector.pt")
    )
    parser.add_argument("--samples", type=Path, default=default_samples())
    parser.add_argument("--provider", default="atrust")
    parser.add_argument("--threshold", type=float, default=0.30)
    parser.add_argument("--tolerance", type=float, default=20.0)
    parser.add_argument("--candidate-limit", type=int, default=0)
    parser.add_argument("--detector-weight", type=float, default=0.0)
    parser.add_argument("--shift-radius", type=int, default=0)
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args(argv)

    embedder = load_embedder(args.embedder)
    detector = load_detector(args.detector)
    if not args.evaluate:
        parser.print_help()
        return 1
    import json

    print(
        json.dumps(
            evaluate(
                args.samples,
                args.provider,
                embedder,
                detector,
                args.threshold,
                args.tolerance,
                args.candidate_limit,
                args.detector_weight,
                args.shift_radius,
            ),
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
