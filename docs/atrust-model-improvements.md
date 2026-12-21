# aTrust model improvement plan

> Status: ideas and experiments for the aTrust click pipeline.
> Last updated: 2026-12-20. Current model card: [atrust-model.md](atrust-model.md).
> The bundled dataset has 328 labels (302 fully reviewed); active checkpoints
> in `clickcaptcha/models/` were trained/evaluated on the earlier 285-sample
> snapshot and kept because all 328 retrain/follow-up candidates scored lower on
> the fixed 78-image validation split. Active default: `smoke2` +
> `embedder_ft.pt` at weight `0.15` → 52/78 exact (66.7%).

## Training cost overview

The two training jobs optimize different parts of the pipeline and therefore
have very different cost profiles:

- **Embedder (`clickcaptcha.trainer.train`)**: starts from the synthetic
  `embedder.pt` CNN and runs real-pair triplet fine-tuning (for example 800
  optimizer steps, batch 32). Each step only processes 32x32 grayscale crops
  through a small 128-d CNN; no full image, detector, augmentation pipeline or
  mAP validation is involved. That is why it finishes quickly on CPU.
- **YOLO detector (`scripts/train_clean_background_detector.sh`)**: rebuilds
  background templates, exports the clean-background dataset, then trains
  YOLO11n for 20 epochs at 416x416, batch 8. Each epoch runs dozens of
  full-image forward/backward batches through the backbone/neck/head (box,
  class and DFL losses), then a full validation pass with NMS/mAP, EMA and
  checkpointing. CPU-only training makes this much slower even though the epoch
  count looks small compared with 800 embedder steps.

All retrains should use a fresh run directory under git-ignored `runs/` (see
`scripts/retrain_atrust.sh`) so candidates never overwrite the active models or
each other.

## Improvement experiments

### 1. Hard-example mining in Review

**What:** Prioritize samples with `suggestion_outcome == "edited"`, low point
margins, or point conflicts instead of labeling random new images.

**Why it should help:** Random samples are mostly easy and repeat patterns the
model already knows. Edited points and low-margin decisions sit near the
decision boundary (usually similar-looking glyphs, rotated/low-contrast glyphs
or overlapping boxes). Training or reviewing those cases adds far more
information per label, especially for the embedder's assignment step. It also
reduces the chance that the reported accuracy is dominated by easy samples.

**How to measure:** track per-point accepted rate on the fixed validation split
and the count of edited samples whose model prediction was the wrong glyph.
Watch point #2/#3 separately because they currently have lower acceptance than
point #1.

### 2. Retest detector/embedder combinations on the new snapshot

**What:** Compare on the same validation split:

- current `smoke2` + current `embedder_ft`
- `smoke2` + new 328 embedder
- `cleanbg328` + current/new embedder
- optionally reviewed-only detector training vs all six-box samples

**Why it should help:** The 328 snapshot adds new backgrounds, layouts and
reviewed corrections. Old background templates and detector weights may miss
new glyph positions/styles; refreshing templates and fine-tuning on the new
distribution should raise target recall and reduce missing/extra boxes.
However, a detector that produces exactly six boxes can still have lower exact
click accuracy if its boxes localize slightly differently, so promote only when
end-to-end exact click improves on the fixed split.

**Trade-off:** Reviewed-only data has cleaner boxes but much less volume; use
it as a comparison, not automatically as the default. Larger `imgsz` (512/640)
or more epochs may improve small-glyph recall but increase CPU inference and
training cost.

### 3. Strengthen the embedder

**What:** Try:

- `--curve-aug` (smooth nonlinear bend/shear augmentation on scene crops,
  directly mimicking the captcha's curved glyph rendering)
- `--background-negatives` (real pairs with background patches as negatives)
- `--hard-negatives` + `--edited-weight 2.0` (mine hardest same-image lookalike
  glyphs online and oversample edited/corrected samples)
- more real steps (1200-1600) with validation early stopping
- sweep `--embedder-weight` around `0.10-0.25`
- optionally a stronger metric-learning objective/head (e.g. classification/
  ArcFace auxiliary loss)

**Why it should help:**

- **Background negatives** teach the embedder that photo texture is not a
  glyph, reducing false similarity in cluttered regions.
- **Rotation/scale/contrast augmentation** exposes the network to the exact
  variations present in scene glyphs (caption glyphs are upright, scene glyphs
  are rotated and shaded), improving invariance without collecting more data.
- **More steps with early stopping** let the small CNN converge further while
  retaining the best validation checkpoint instead of the last one.
- **Weight tuning** balances geometric template correlation and learned
  semantic similarity. Too much embedder weight can override a good local
  template match; too little wastes the fine-tuned representation. A fixed
  validation sweep selects the best trade-off rather than guessing.

### 4. Improve assignment, reranking and abstention

**What:**

- Tune assignment objective (`sum` vs `row_z` vs `row_norm`) and candidate
  top-k reranking.
- Use per-point confidence/margin thresholds to abstain or let the caller retry
  when an assignment is ambiguous.
- Use detector confidence plus template and embedder scores as a combined
  ranking signal for overlapping glyphs.

**Why it should help:** Most remaining end-to-end errors are assignment errors
(clicking a similar distractor) rather than missing glyphs. Margins encode
ambiguity: a wrong glyph often has a close runner-up, while a clear match has
a large gap. Abstaining on low-margin samples avoids guaranteed wrong login
attempts, and for a gateway allowing retries this can lower the all-attempts
failure rate even if it reduces automatic coverage slightly. Reranking with
multiple signals breaks ties in overlapping boxes where local template scores
alone are noisy.

**How to measure:** bucket exact-click accuracy by confidence/margin; choose a
threshold that maximizes expected login success under the retry budget, not
just raw coverage. Confirm the threshold on held-out validation data.

### 5. Detector recall repair and complementary detectors

**What:** Keep residual connected-component repair for missing boxes, and
compare clean-background detection with raw-image detection (union,
intersection, or detector-specific disagreement handling).

**Why it should help:** Residual masks catch small/clipped glyphs that YOLO
scores below threshold because background subtraction gives near-perfect
contrast. Conversely, raw images retain texture cues when the background model
falls back to an unknown photo. Combining them can restore the sixth box while
filtering residual noise with size/aspect/score constraints. Use an ensemble
only when it improves the fixed validation split; full ensembling increases CPU
latency.

### 6. Failure-mode analysis before changing architecture

**What:** On the fixed 78-image validation split, categorize every failure as:

1. detector missed target / extra box / wrong localization
2. assignment picked the wrong glyph box
3. localization error but correct glyph (distance >15 px)
4. caption prompt parse failure

**Why it should help:** The pipeline's metrics are separable: target recall
measures detector recall, exact-six measures box count, point accuracy measures
assignment/localization, and exact click requires all three points within
tolerance. Classifying errors prevents spending time on the embedder when the
real bottleneck is a missing box (or vice versa). It also gives a direct
regression metric for each proposed change.

### 7. Calibration and live acceptance checks

**What:** Keep the 15 px validation tolerance as a proxy, track confidence
calibration, and run small polite live measurements when a low-risk account is
available. Report the expected 3-attempt error rate using the measured
per-attempt exact rate.

**Why it should help:** Offline tolerance may differ from the gateway's
acceptance radius, and validation splits are small (78 images). Calibration
connects model confidence to actual acceptance, while live checks catch
distribution shifts that offline validation misses. Use confidence buckets to
decide when automatic submission is safe and when fallback to the interactive
dialog is preferable.

## Results so far (2026-12-20)

- **Embedder weight sweep (done):** on the 78-image 328 val split, weight `0.15`
  reached **86.3% point / 66.7% exact (52/78)** versus 84.6% / 64.1% (50/78) at
  the old `0.25`. Default promoted to `0.15`.
- **328 retrain candidates (done):** `embedder_ft_328` best 51/78 exact and
  `cleanbg328` best 51/78; neither beat the current default, so both remain in
  `runs/atrust-328/` without promotion.
- **Margin/confidence gate (done):** min confidence `>= 0.603` gives 50%
  coverage at 94.9% precision; min assignment margin `>= 0.117` gives 27%
  coverage at 100% precision. Reproduce with
  `scripts/calibrate_atrust_matcher.py`.
- **Curve augmentation and hard-negative experiments (done):** controlled
  embedder runs on the 78-image split showed no win over the current default:

  | embedder candidate | best weight | point accuracy | exact click |
  | :--- | ---: | ---: | ---: |
  | **current `embedder_ft.pt` (285)** | **0.15** | **86.3%** | **66.7% (52/78)** |
  | fresh 328 baseline | 0.10-0.15 | 85.5% | 65.4% (51/78) |
  | `--curve-aug` | 0.10-0.15 | 85.5% | 65.4% (51/78) |
  | `--hard-negatives --background-negatives --edited-weight 2.0` | 0.10-0.15 | 83.8% | 64.1% (50/78) |

  Neither experiment beat the current default, so nothing was promoted; keep
  candidates and `results.json` under git-ignored
  `runs/atrust-exp-328-v2/`. The hard-negative/edited-weight run overfit the
  small edited subset slightly; curve augmentation roughly matched the fresh
  baseline. A model.train() restore after validation was reverted because it
  degraded the fresh baseline (46/78).
- **Methodology caveat:** embedder fine-tuning currently uses a random
  20% validation split from the same snapshot, while end-to-end evaluation uses
  a different hash-based split; images can appear in embedder training and the
  pipeline validation split at the same time. All candidates shared this
  caveat, but future comparisons should hold out the pipeline validation
  entries from embedder fine-tuning for an unbiased estimate.
- **Validation error taxonomy (done, 2026-12-20):** on the same 78-image split
  (`embedder_weight=0.15`), 26 samples fail with 32 wrong points:

  | failure category | wrong points | share |
  | :--- | ---: | ---: |
  | assigned to a distractor glyph | 27 | 84.4% |
  | assigned to another target glyph | 3 | 9.4% |
  | detector missed expected target | 1 | 3.1% |
  | localization error on same glyph | 1 | 3.1% |

  At sample level: 18 have a single distractor assignment error, 3 have two
  distractor errors, 3 mix distractor + other-target errors, 1 is a detector
  miss and 1 is same-glyph localization. Caption prompt boxes differ from
  stored prompt boxes on 1/78 samples. Reproduce with
  `scripts/analyze_atrust_failures.py`.

  This makes the priority clear: nearly all remaining errors are matcher
  assignment errors, specifically picking distractor boxes. The previous
  hard-negative experiment only mined the other two **target** glyphs in each
  image, not the ~3 distractor glyph boxes; that is the likely reason it did
  not help. The calibrated confidence gate already rejects many of these
  low-margin failures (0.60 threshold keeps ~50% coverage at ~95% precision).
- **Distractor hard-negative + held-out split experiment (done):** added
  distractor glyph crops to the hard-negative pool and added
  `--holdout-pipeline-val` so the 78 pipeline-validation images are excluded
  from embedder training/early stopping. Results on the same 78-image split:

  | embedder candidate | best weight | point accuracy | exact click |
  | :--- | ---: | ---: | ---: |
  | **current `embedder_ft.pt` (285)** | **0.15** | **86.3%** | **66.7% (52/78)** |
  | holdout baseline (200 train / 50 val) | 0.10–0.15 | 85.5% | 65.4% (51/78) |
  | distractor hard-neg + holdout | 0.15 | 82.1% | 62.8% (49/78) |
  | distractor hard-neg + random split | 0.20–0.25 | 82.9% | 62.8% (49/78) |

  Including distractors as hard negatives did not improve assignment; both
  variants were slightly worse than the holdout baseline. The holdout baseline
  (51/78) is close to the previous random-split baseline (51/78), so split
  leakage was not the main reason. Keep current default; artifacts are in
  `runs/atrust-exp-328-v3/`.
- **ddddocr OCR + preprocessing feasibility (done, 2026-12-21):** tested
  `ddddocr` as an additional glyph-matching signal with
  `scripts/eval_atrust_ocr.py` (run via
  `uv run --extra click --with ddddocr python scripts/eval_atrust_ocr.py`).
  Prompt glyph OCR is usable, and the candidate preprocessing strategy matters
  a lot. Full 328-image dataset results (baseline `205/328 = 62.5%` exact,
  `824/981` points, point accuracy `83.7%`):

  | candidate preprocessing | target OCR match | distractor false match | best OCR weight | all-data exact | all-data point accuracy |
  | :--- | ---: | ---: | ---: | ---: | ---: |
  | `binary_current` | 34.9% | 0.47% | 0.5 | 222/328 (67.7%) | 87.0% |
  | `soft_mask` | **47.6%** | 0.59% | 0.5 | **232/328 (70.7%)** | **88.2%** |
  | `soft_mask_denoise` | 46.1% | 0.63% | 0.5 | 231/328 (70.4%) | 87.9% |
  | `gray_contrast` | 38.3% | 0.86% | 0.5-1.0 | 225/328 (68.6%) | 86.3% |

  On the 78-image val split alone, baseline `52/78 (66.7%)` improved to
  `55/78 (70.5%)` with `soft_mask` and `56/78 (71.8%)` with `gray_contrast` at
  weight 0.5. `soft_mask` (RGB background residual normalized to a continuous
  anti-aliased glyph mask) gives the best overall recall/accuracy trade-off:
  it raises target OCR match from 34.9% to 47.6% while distractor false matches
  stay at 0.59%. Train/held-out calibration with `soft_mask`:

  | split | baseline exact | weight 0.3-0.5 | weight 0.6-0.75 |
  | :--- | ---: | ---: | ---: |
  | train (250) | 153/250 (61.2%) | 177/250 (70.8%) | 178/250 (71.2%) |
  | val (78) | 52/78 (66.7%) | **55/78 (70.5%)** | 54/78 (69.2%) |

  Weight `0.5` was selected from the train plateau and keeps the val gain; the
  higher train weights overfit val slightly. The optional OCR reranker is now
  implemented in `clickcaptcha/atrust/ocr.py` and wired into
  `match_candidates` / `solve_decoded_image` / `pipeline` / `atrust_server` as
  an opt-in flag (`--ocr-weight 0.5`; default `0.0`, no `ddddocr` dependency).
  Use `uv run --extra click --with ddddocr python -m clickcaptcha.pipeline
  --evaluate --provider atrust --split val --ocr-weight 0.5` (or install
  `ddddocr` in the environment) to enable it. Results are saved under
  git-ignored `runs/atrust-ocr-*`.
- **Next experiment:** instead of further triplet embedding tweaks, analyze
  candidate-level ranking on the remaining distractor failures (is the correct
  box present and ranked 2nd/3rd?) and try a lightweight supervised reranker or
  calibrated point-level gate using template score, embedder score, detector
  confidence, box size/angle, and prompt position. Keep pipeline validation
  held out from any supervised reranker training. Use
  `scripts/train_atrust_embedder.sh` with `CURVE_AUG=1`, `HARD_NEGATIVES=1`,
  `BACKGROUND_NEGATIVES=1`, `EDITED_WEIGHT=2.0`, or `HOLDOUT_PIPELINE_VAL=1`
  to keep each run in its own `runs/atrust-<timestamp>/` directory.

## Evaluation protocol and guardrails

- Compare every candidate on the **same deterministic validation split** and
  report target recall, exact-six rate, point accuracy, exact click, and median
  error.
- Never promote a model based on a training-set or embedder-only score alone;
  require an end-to-end val improvement (especially exact click).
- Store every retrain under `runs/atrust-<timestamp>/` and keep previous
  checkpoints available for rollback.
- Log changed predictions and outcomes with the existing `labeler_audit` JSON
  lines so regressions can be traced to specific samples.
- Prefer small, isolated experiments: one change per run, then promote only the
  measured winner and update [atrust-model.md](atrust-model.md) with results.
