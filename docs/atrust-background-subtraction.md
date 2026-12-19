# aTrust fixed-background subtraction

## Why

The aTrust click CAPTCHA always uses one of a small set of fixed background
photos. Glyphs are rendered on top of the photo, so if we reconstruct the clean
background for each type, subtracting it isolates the white/outlined glyphs.

On the 220-sample cleaned snapshot (`datasets/atrust`):

- clustering low-resolution photo thumbnails (bright glyph pixels masked) finds
  **5 background types** with cluster sizes `35 / 43 / 57 / 45 / 40`;
- within-type thumbnail distances are very small, while different types are
  clearly separated;
- one type only appears in the `272×216` image shape; the other four appear in
  the `272×192` shape.

Residual analysis confirms the background is pixel-aligned: outside glyph boxes
the difference from the median background is almost always 0–5, while glyph
pixels have much larger residuals.

## Implementation

Module: `clickcaptcha/backgrounds.py`.

1. **Build templates**
   - Group samples by photo shape `(height, width)`.
   - Cluster same-shape photos using masked `34×20` thumbnails and a distance
     threshold (`18.0` by default).
   - Reconstruct each background from the per-pixel **median** of its cluster,
     which removes glyphs even when positions overlap across samples.
   - Refine cluster assignments against the median templates for a couple of
     iterations; drop tiny clusters (`< 3` samples).

2. **Match a new image**
   - Compare its masked thumbnail against templates of the same shape.
   - Fall back to the original image if no template is close enough.

3. **Clean the scene**
   - Compute grayscale luminance difference `abs(gray(photo) - gray(template))`
     per pixel; using luminance instead of max RGB difference avoids treating
     color-graded/tinted variants of the same background as foreground.
   - Keep pixels with residual `>= 20`; replace all other photo pixels with
     gray (`128`), leaving the caption strip untouched.
   - The cleaned image is used for both YOLO detection and template matching.

The default model path is:

```text
clickcaptcha/models/atrust_backgrounds.npz
```

This file is generated from the local sample store / `datasets/` and is
gitignored (it is derived from vendor background photos).

## Usage

Build or refresh the background templates:

```bash
uv run --extra click python -m clickcaptcha.backgrounds build \
  --samples datasets --provider atrust
python -m clickcaptcha.backgrounds info
```

Pipeline evaluation automatically uses the default background model when the
file exists. Disable it for comparisons with `--no-background`:

```bash
# with background cleanup (default when model file exists)
uv run --extra click python -m clickcaptcha.pipeline \
  --evaluate --provider atrust --split val

# raw images only
uv run --extra click python -m clickcaptcha.pipeline \
  --evaluate --provider atrust --split val --no-background

# sweep the residual threshold on the fixed validation split
uv run --extra click python scripts/tune_background_threshold.py \
  --samples datasets --provider atrust --thresholds 12,16,20,25

# export a background-cleaned dataset, retrain, and compare end-to-end
bash scripts/train_clean_background_detector.sh
```

The labeler's `/api/detect` and `/api/propose` paths also use the background
model automatically when it is present, so the Label page benefits from cleaner
detection and matching. Label and Review also have a **Clean bg / 去背景** toggle:
it calls `/api/bg-clean` and displays an RGBA image with non-glyph photo pixels
truly transparent (caption strip remains visible), so the webpage/stage styling
(white background) shows through and glyph/box review is much easier.

## Results (historical 67-image split on the 285-sample snapshot, tolerance 15 px)

Measured 2026-12-19 with `embedder_ft.pt` at the then-default weight `0.25`
and the 220-snapshot `atrust_backgrounds.npz`; see
[atrust-model.md](atrust-model.md) for current calibration on the 328-snapshot
78-image validation split and training commands. Current default metrics on the
328 split with weight `0.15`: **99.6% target recall, 86.3% point accuracy,
66.7% exact click (52/78), 1.4 px median error**; the 328-rebuilt background
model gave the same point/exact scores but 97.4% exact-six vs 98.7% for the
local 220 build, so the latter is kept locally.

| detector / input (residual threshold 20) | target recall | exact-six boxes | point accuracy | exact click | median error |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `smoke2`, background + template only | 99.5% | 98.5% | 82.1% | 56.7% | 2.0 px |
| `smoke2`, background + `embedder_ft` (default) | **99.5%** | 98.5% | **85.6%** | **65.7%** | 1.4 px |
| `cleanbg285`, background + template only | 99.5% | **100%** | 81.6% | 56.7% | **1.4 px** |
| `cleanbg285`, background + `embedder_ft` | 99.5% | **100%** | 85.1% | 64.2% | **1.4 px** |

Notes:

- Box deduplication plus top-6 capping gives ~98.5% images with exactly six
  boxes with `smoke2`; `cleanbg` training on cleaned scenes reaches 100%
  exact-six on this split.
- Background cleaning's main gains are **full target recall** and much better
  matching accuracy/median localization: clean white glyphs remove photo clutter
  from template matching.
- `pipeline.match_candidates()` combines template correlation with the fine-tuned
  `embedder_ft.pt` cosine score at calibrated weight `0.15` when available
  (disable with `--no-embedder`). Embedder boost improves both point accuracy
  and exact clicks over template matching alone.
- Clean-scene detector training (`export_boxes --clean-background`) gives perfect
  six-box counts but slightly lower matching accuracy than `smoke2`; `smoke2 +
  background + embedder` remains the default best combination.
- Incomplete boxes can be repaired in place with residual components:
  `python -m clickcaptcha.labeler.clean_boxes --provider atrust --repair-auto`.
  The current 328-sample snapshot has 325/328 samples with six glyph boxes
  (3 remain at five) and 302 samples with all boxes marked reviewed.

## Limitations / next steps

- New background types fall back to the original image until enough samples
  accumulate to build a template (`min_cluster_size=3`).
- Templates are shape-specific; a new capture resolution needs its own cluster.
- Residual connected components alone merge physically overlapping glyphs, so
  YOLO remains the instance detector while background cleaning removes clutter.
- Future: generate pseudo-labels/clean glyph masks from residuals, train a
  detector on background-cleaned images, and optionally feed the residual mask
  into the matcher/recognizer.
