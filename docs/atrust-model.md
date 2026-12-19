# aTrust click CAPTCHA model card

> Status: trained pipeline used by the labeler, Label detection, Review
> predictions and `/api/atrust/models`. Last updated: 2026-12-20.
> See [click-captcha.md](click-captcha.md) for the pipeline/UI,
> [atrust-background-subtraction.md](atrust-background-subtraction.md) for
> background subtraction details, and
> [atrust-model-improvements.md](atrust-model-improvements.md) for experiment
> results. VONE uses a separate model and dataset.

## Dataset snapshot

- Current bundled `datasets/atrust/index.jsonl` + PNGs: **328 click samples**.
- **302** samples have all boxes marked reviewed; **325/328** have six glyph
  boxes (3 have five); all 328 have three click points.
- **Active checkpoints were trained/evaluated on the earlier 285-sample
  snapshot** (151 reviewed boxes at that time). Retraining experiments on the
  328 snapshot did not beat the active defaults and were not promoted; see
  [atrust-model-improvements.md](atrust-model-improvements.md).
- Do not mix these samples with VONE text CAPTCHA samples.

## Artifacts

All checkpoints live under `clickcaptcha/models/`, which is **gitignored**.
They are local/derived artifacts; the training scripts and dataset snapshot are
tracked, but a fresh clone must rebuild/download them.

| Role | Path | Status / notes |
| :--- | :--- | :--- |
| Background templates | `atrust_backgrounds.npz` | Generated from samples; local default has 5 templates with cluster counts `35 / 43 / 57 / 45 / 40` (built from the 220-sample snapshot). A 328-snapshot rebuild (`56 / 70 / 72 / 67 / 63`) is under `runs/atrust-328/`; it had the same point/exact scores but slightly lower exact-six (97.4% vs 98.7%), so the 220 build remains local default. Rebuild after new background types appear. |
| Glyph detector | `atrust_yolo_smoke2.pt` | **Default detector.** YOLO11n, trained 2026-12-14, 20 epochs, imgsz 416, batch 8, CPU, no flips, `degrees=15`, seed 0. |
| Glyph detector (candidate) | `atrust_yolo_cleanbg285.pt` | Candidate fine-tuned from `smoke2` on background-cleaned 285 data, 20 epochs, same geometry settings. Kept as a selectable checkpoint; not default. A 328-retrain candidate (`atrust_yolo_cleanbg328.pt`) is under `runs/atrust-328/`; it also did not beat `smoke2`. |
| Matching embedder | `embedder_ft.pt` (+ `.json`) | **Active embedder** used by `pipeline.match_candidates()` at calibrated weight `0.15` (`pipeline.EMBEDDER_WEIGHT`). 128-d, 342-char vocab. Fine-tuned 2026-12-19 from `embedder.pt` on the 285 snapshot. The 328-retrain candidate (`runs/atrust-328/embedder_ft_328.pt`) peaked at 51/78 exact vs 52/78 for the active default and was not promoted. |
| Matching embedder (base) | `embedder.pt` | Synthetic triplet pretraining checkpoint (1500 steps, batch 32, margin 0.3, seed 0, 2026-12-13); kept as the fine-tuning init. |

### Loading and selection

- `pipeline.default_model_path()` prefers `atrust_yolo.pt`, then
  `atrust_yolo_smoke2.pt`; the current default is `smoke2` because
  `atrust_yolo.pt` is absent.
- `pipeline.default_embedder_path()` points at `embedder_ft.pt`.
- `backgrounds.default_background_model_path()` points at
  `atrust_backgrounds.npz`.
- The labeler **Models** tab lists `atrust_yolo*.pt`, shows the active
  background/embedder and dataset counts, and can evaluate each detector on the
  validation split. Evaluate updates the sidecar `<model>.eval.json` cache.
- Labeler **Train** tab jobs write `embedder.pt` (pretrain), `embedder_ft.pt`
  (fine-tune) and `detector.pt` (legacy heatmap detector).

## Training details

### Detector

`atrust_yolo_smoke2.pt` metadata records `yolo11n.pt` as the base model and the
following training arguments: 20 epochs, `imgsz=416`, batch 8, CPU, flips off,
`degrees=15`, seed 0. Its training validation metrics were mAP50 `0.7234`,
recall `0.7097`.

The clean-background candidate is produced with:

```bash
bash scripts/train_clean_background_detector.sh
```

Each invocation writes its background templates, exported clean-background
dataset, YOLO run and candidate checkpoint into a fresh git-ignored
`runs/atrust-<timestamp>/` directory (override with `RUN_DIR=...` /
`RUN_ID=...`), so retrains never overwrite active models. The 285 candidate's
training validation metrics were mAP50 `0.8039`, recall `0.8327`; the 328
candidate was trained with the same settings (20 epochs, imgsz 416, batch 8,
CPU, flips off, `degrees=15`).

### Matching embedder

`embedder_ft.pt` was fine-tuned from `embedder.pt` on a random 228 train / 57
validation split of the 285 snapshot (`val_fraction=0.2`, seed 0, batch 32,
margin 0.3). Its checkpoint metadata records embedder-only validation point
accuracy `80.7%` / exact `54.4%` on the 57-image split; the `.json` sidecar
scores all 285 images at point accuracy `81.9%` / exact `53.7%`. These are
embedder-only matching numbers, not end-to-end detector+matcher results.

Fine-tune into an isolated run directory with:

```bash
bash scripts/train_atrust_embedder.sh
# or:
RUN_DIR=runs/atrust-$(date +%Y%m%d-%H%M%S) \
  EMBEDDER_STEPS=800 \
  bash scripts/train_atrust_embedder.sh
```

The script keeps output under git-ignored `runs/atrust-<timestamp>/` and
supports `CURVE_AUG=1`, `HARD_NEGATIVES=1`, `BACKGROUND_NEGATIVES=1`,
`EDITED_WEIGHT=2.0`, and `HOLDOUT_PIPELINE_VAL=1` for controlled experiments.
Use `--holdout-pipeline-val` for unbiased end-to-end comparisons: it excludes
the pipeline hash-validation images from embedder train/early-stop splits.
When retraining, keep the previous checkpoint and promote only if end-to-end
exact click improves on the fixed validation split.

## End-to-end evaluation

Run on the deterministic **78-image** hash validation split of the current 328
snapshot (`val_fraction=0.2`), tolerance 15 px per point:

```bash
./.venv/bin/python -m clickcaptcha.pipeline \
  --evaluate --provider atrust --split val
```

Historical 2026-12-19 results on the 285 snapshot's 67-image split at the
then-default weight `0.25` (the default was later recalibrated to `0.15`; see
the current 328-snapshot calibration below):

| pipeline | target recall | exact-six boxes | point accuracy | exact click | median error |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `smoke2` + background + `embedder_ft` **(default)** | 99.5% (200/201) | 98.5% (66/67) | **85.6%** (172/201) | **65.7%** (44/67) | 1.4 px |
| `smoke2` + background, no embedder | 99.5% (200/201) | 98.5% (66/67) | 82.1% (165/201) | 56.7% (38/67) | 2.0 px |
| `cleanbg285` + background + `embedder_ft` | 99.5% (200/201) | **100%** (67/67) | 85.1% (171/201) | 64.2% (43/67) | 1.4 px |
| `cleanbg285` + background, no embedder | 99.5% (200/201) | **100%** (67/67) | 81.6% (164/201) | 56.7% (38/67) | 1.4 px |

Mean point error for the default pipeline is 14.8 px (median 1.4 px; the mean
is inflated by a few wrong assignments). `cleanbg285` fixes the remaining
missing sixth box, but `smoke2` has slightly better point/exact-click accuracy,
so `smoke2` stays the default. Re-run the Models-tab **Evaluate** action after
changing checkpoints so the `.eval.json` sidecar is not stale.

### 2026-12-20 328-snapshot matcher calibration

On the fixed 78-image validation split of the 328 snapshot (67 old val + 11 new
samples), using `smoke2` + `embedder_ft.pt`. Current default metrics at weight
`0.15`: target recall **99.6%**, point accuracy **86.3%**, exact click
**66.7% (52/78)**, median error **1.4 px** (exact-six **98.7%** with the local
220 background templates, **97.4%** with the 328 rebuild).

| embedder weight | point accuracy | exact click |
| ---: | ---: | ---: |
| 0.10 | 84.6% | 61.5% (48/78) |
| **0.15 (new default)** | **86.3%** | **66.7% (52/78)** |
| 0.20 | 85.5% | 65.4% (51/78) |
| 0.25 (old default) | 84.6% | 64.1% (50/78) |
| 0.30 | 83.3% | 60.3% (47/78) |

Detector metrics are unchanged across weights (target recall 99.6%, exact-six
~98.7% with the local 220-snapshot background model), confirming the gain is
from assignment/ranking rather than detection. Assignment modes (`sum`, `row_z`,
`row_norm`) tie at weight `0.15`; keep `sum`.

The retrained 328 candidates and follow-up experiments did **not** beat the
current default on this split:

| candidate | best exact click | point accuracy | decision |
| :--- | ---: | ---: | :--- |
| **active `smoke2` + `embedder_ft.pt` (285)** | **52/78 (66.7%)** | **86.3%** | **keep** |
| `smoke2` + `embedder_ft_328` | 51/78 (65.4%) | 85.5% | not promoted |
| `cleanbg328` + `embedder_ft` | 51/78 (65.4%) | 85.9% | not promoted |
| fresh 328 baseline | 51/78 (65.4%) | 85.5% | reference |
| `--curve-aug` | 51/78 (65.4%) | 85.5% | no gain |
| hard negatives (targets) + edited weight | 50/78 (64.1%) | 83.8% | worse |
| holdout baseline (no pipeline-val leak) | 51/78 (65.4%) | 85.5% | reference |
| distractor hard-neg + holdout | 49/78 (62.8%) | 82.1% | worse |
| distractor hard-neg + random split | 49/78 (62.8%) | 82.9% | worse |

Candidates are kept under git-ignored `runs/atrust-328/`,
`runs/atrust-exp-328-v2/`, and `runs/atrust-exp-328-v3/`; the default
checkpoints remain `smoke2` + `embedder_ft.pt` at weight `0.15`. The validation
error taxonomy shows **30/32 wrong points are assignment errors** (27 chose a
distractor glyph, 3 another target glyph); only 1 detector miss and 1
same-glyph localization error remain (details in
[atrust-model-improvements.md](atrust-model-improvements.md)).

Confidence/margin gating curves for the calibrated default (min per-point
confidence is `pipeline` `confidence`; assignment margin is the gap between the
best and best-alternative global assignment):

| gate | coverage | exact among submitted |
| :--- | ---: | ---: |
| no gate | 100% | 66.7% (52/78) |
| min confidence ≥ 0.543 | 76% | 79.7% (47/59) |
| min confidence ≥ 0.603 | 50% | 94.9% (37/39) |
| min assignment margin ≥ 0.064 | 50% | 92.3% (36/39) |
| min assignment margin ≥ 0.117 | 27% | 100% (21/21) |

`AtrustSolver` now exposes `point_confidences`, `point_row_margins` and
`point_assignment_margins` and accepts optional `--min-confidence` /
`--min-assignment-margin` flags; below threshold it returns
`captcha_not_solvable` (422) so the client can fall back without submitting a
wrong attempt. A conservative starting gate is confidence `0.60` (~50% coverage,
~95% precision on this split); choose a lower threshold if automation coverage
matters more. Use `scripts/calibrate_atrust_matcher.py` to reproduce the sweep
and thresholds.

## Local serving for validation

The packaged `vpngui-wails` app now bundles an ONNX export of this pipeline and
starts it on demand over stdin/stdout. `clickcaptcha.atrust_server` remains the
development/manual wrapper for the PyTorch checkpoints:

```bash
./.venv/bin/python -m clickcaptcha.atrust_server --host 127.0.0.1 --port 8099
```

It preloads `atrust_yolo_smoke2.pt`, `embedder_ft.pt` and
`atrust_backgrounds.npz`, serves `GET /health` and `POST /solve`, and returns
the click coordinates plus pipeline confidence, per-point confidence/margins and
the model identifier. Optional `--min-confidence 0.60` or
`--min-assignment-margin 0.12` enables server-side abstention. Start the GUI
with:

```bash
VPNGUI_CAPTCHA_CLICK_SOLVER=http://127.0.0.1:8099/solve \
VPNGUI_CAPTCHA_CLICK_MAX_AUTO=1 vpngui
```

`MAX_AUTO=1` uses the model for the first click challenge of a login and falls
back to the human dialog after the budget is spent. A solver error or low
confidence falls back without consuming the budget. This is the preferred way
to measure live acceptance before packaging a native runtime; see
[click-captcha.md](click-captcha.md#integration).

## Retry / login reliability estimate

Using the current calibrated default's exact-click rate `66.7%` (52/78 on the
328 validation split) as the per-attempt success probability and assuming every
retry gets a fresh independent CAPTCHA:

| attempt budget | all attempts wrong | login succeeds |
| :--- | ---: | ---: |
| 1 attempt | 33.3% | 66.7% |
| 3 attempts total | `0.333³` = **3.7%** | **96.3%** |
| 3 retries = 4 attempts total | `0.333⁴` = **1.2%** | **98.8%** |
| 5 attempts total | `0.333⁵` = **0.4%** | **99.6%** |

`vpnc`/aTrust client note: the bundled
`easyconnect-go/client/atrust/auth/auth.go` uses `maxAttempts = 5` total
attempts and fetches a new CAPTCHA after each failure. That is a client-side
loop cap, not proof of the gateway's own limit. The 15 px tolerance is an
evaluation proxy; the gateway's exact acceptance radius is not known.

## Improvement ideas

See [atrust-model-improvements.md](atrust-model-improvements.md) for prioritized
experiment ideas, expected benefits and the fixed-split evaluation protocol.

## Retraining checklist

1. Review/fix boxes, then export data or let the background script export the
   six-box subset.
2. Rebuild `atrust_backgrounds.npz` if new background photos appear.
3. Fine-tune detector/embedder; keep experimental checkpoints as
   `atrust_yolo_*.pt` and evaluate each on the fixed val split.
4. Promote only if end-to-end exact clicks improve; keep the previous model
   available for rollback.
5. Update this card with the new snapshot counts, checkpoint metadata and
   validation results (including the retry table).
