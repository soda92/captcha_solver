# aTrust click CAPTCHA model card

> Status: trained pipeline used by the labeler, Label detection, Review
> predictions and `/api/atrust/models`. Last updated: 2026-12-19.
> See [click-captcha.md](click-captcha.md) for the pipeline/UI and
> [atrust-background-subtraction.md](atrust-background-subtraction.md) for
> background subtraction details. VONE uses a separate model and dataset.

## Dataset snapshot

- `datasets/atrust/index.jsonl` + PNGs: **285 click samples**.
- Box provenance: **151** `boxes_source: "review"`, **134** `"auto"`.
- **275/285** samples have six glyph boxes (129/134 auto and 146/151 review);
  all 285 have three click points.
- Do not mix these samples with VONE text CAPTCHA samples.

## Artifacts

All checkpoints live under `clickcaptcha/models/`, which is **gitignored**.
They are local/derived artifacts; the training scripts and dataset snapshot are
tracked, but a fresh clone must rebuild/download them.

| Role | Path | Status / notes |
| :--- | :--- | :--- |
| Background templates | `atrust_backgrounds.npz` | Generated from samples; 5 templates with cluster counts `35 / 43 / 57 / 45 / 40` (built from the 220-sample snapshot at build time). Rebuild after adding background types. |
| Glyph detector | `atrust_yolo_smoke2.pt` | **Default detector.** YOLO11n, trained 2026-12-14, 20 epochs, imgsz 416, batch 8, CPU, no flips, `degrees=15`, seed 0. |
| Glyph detector (candidate) | `atrust_yolo_cleanbg285.pt` | Candidate fine-tuned from `smoke2` on background-cleaned 285 data, 20 epochs, same geometry settings. Kept as a selectable checkpoint; not default. |
| Matching embedder | `embedder_ft.pt` (+ `.json`) | **Active embedder** used by `pipeline.match_candidates()` at weight `0.25` (`pipeline.EMBEDDER_WEIGHT`). 128-d, 342-char vocab. Fine-tuned 2026-12-19 from `embedder.pt` on the 285 snapshot. |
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

The clean-background candidate was produced from the 285 snapshot with:

```bash
bash scripts/train_clean_background_detector.sh
# or manually:
WORK=/tmp/atrust-yolo-285
python -m clickcaptcha.labeler.export_boxes \
  --samples datasets --provider atrust --dest "$WORK" \
  --min-glyphs 6 --max-glyphs 6 --clean-background
printf 'path: %s\ntrain: images/train\nval: images/val\nnames:\n  0: glyph\n' \
  "$(cd "$WORK" && pwd)" > "$WORK/data.yaml"
./.venv/bin/yolo detect train data="$WORK/data.yaml" \
  model=clickcaptcha/models/atrust_yolo_smoke2.pt \
  epochs=20 imgsz=416 batch=8 device=cpu \
  fliplr=0.0 flipud=0.0 degrees=15.0
```

The script rewrites `data.yaml` with an absolute dataset path before training.
Its training validation metrics were mAP50 `0.8039`, recall `0.8327`.

### Matching embedder

`embedder_ft.pt` was fine-tuned from `embedder.pt` on a random 228 train / 57
validation split of the 285 snapshot (`val_fraction=0.2`, seed 0, batch 32,
margin 0.3). Its checkpoint metadata records embedder-only validation point
accuracy `80.7%` / exact `54.4%` on the 57-image split; the `.json` sidecar
scores all 285 images at point accuracy `81.9%` / exact `53.7%`. These are
embedder-only matching numbers, not end-to-end detector+matcher results.

Fine-tune from the labeler Train tab or CLI:

```bash
./.venv/bin/python -m clickcaptcha.trainer.train \
  --steps 0 --init clickcaptcha/models/embedder.pt \
  --real-steps 800 --batch 32 \
  --out clickcaptcha/models/embedder_ft.pt
```

When retraining the embedder, keep a backup of the previous checkpoint and
compare both on the end-to-end validation split before promoting.

## End-to-end evaluation

Run on the deterministic 67-image hash validation split (`val_fraction=0.2`),
tolerance 15 px per point:

```bash
./.venv/bin/python -m clickcaptcha.pipeline \
  --evaluate --provider atrust --split val
```

Measured 2026-12-19 with the active `atrust_backgrounds.npz` and
`embedder_ft.pt`:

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

## Local serving for validation

The packaged `vpngui-wails` app now bundles an ONNX export of this pipeline and
starts it on demand over stdin/stdout. `clickcaptcha.atrust_server` remains the
development/manual wrapper for the PyTorch checkpoints:

```bash
./.venv/bin/python -m clickcaptcha.atrust_server --host 127.0.0.1 --port 8099
```

It preloads `atrust_yolo_smoke2.pt`, `embedder_ft.pt` and
`atrust_backgrounds.npz`, serves `GET /health` and `POST /solve`, and returns
the click coordinates plus the pipeline confidence and model identifier. Start
the GUI with:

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

Using the default pipeline's exact-click rate `65.7%` as the per-attempt
success probability and assuming every retry gets a fresh independent CAPTCHA:

| attempt budget | all attempts wrong | login succeeds |
| :--- | ---: | ---: |
| 1 attempt | 34.3% | 65.7% |
| 3 attempts total | `0.343³` = **4.0%** | **96.0%** |
| 3 retries = 4 attempts total | `0.343⁴` = **1.4%** | **98.6%** |
| 5 attempts total | `0.343⁵` = **0.5%** | **99.5%** |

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
