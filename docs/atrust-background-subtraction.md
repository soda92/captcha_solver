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
   - Compute `max(abs(photo - template))` per pixel.
   - Keep pixels with residual `>= 25`; replace all other photo pixels with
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
```

The labeler's `/api/detect` and `/api/propose` paths also use the background
model automatically when it is present, so the Label page benefits from cleaner
detection and matching. Label and Review also have a **Clean bg / 去背景** toggle:
it calls `/api/bg-clean` and displays an opaque cleaned image with non-glyph
photo pixels replaced by a checkerboard grid background (caption strip remains
visible), making glyph/box review much easier without depending on page alpha.

## Results (50-image validation split, tolerance 15 px)

| detector | input | target recall | point accuracy | exact click | median error |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `atrust_yolo_smoke2.pt` | raw | 92.7% | 65.3% | 42.0% | 2.9 px |
| `atrust_yolo_smoke2.pt` | background-cleaned | **99.3%** | **78.7%** | **52.0%** | **2.2 px** |
| `atrust_yolo_experimental.pt` | raw | 97.3% | 66.7% | 40.0% | 2.9 px |
| `atrust_yolo_experimental.pt` | background-cleaned | 98.7% | 77.3% | 52.0% | 2.2 px |
| `atrust_yolo_clean1.pt` | raw | 99.3% | 67.3% | 42.0% | 2.8 px |
| `atrust_yolo_clean1.pt` | background-cleaned | 96.7% | 76.7% | 50.0% | 2.2 px |

Notes:

- Box deduplication plus top-6 capping already gives 98% images with exactly six
  boxes before background subtraction.
- Background cleaning's main gains are **full target recall** and much better
  matching accuracy/median localization: clean white glyphs remove photo clutter
  from template matching.
- `atrust_yolo_clean1.pt` was trained on cleaned labels from raw photos; training
  a detector directly on background-cleaned scenes is the natural next step if
  we want to make cleaned input and detector training fully consistent.

## Limitations / next steps

- New background types fall back to the original image until enough samples
  accumulate to build a template (`min_cluster_size=3`).
- Templates are shape-specific; a new capture resolution needs its own cluster.
- Residual connected components alone merge physically overlapping glyphs, so
  YOLO remains the instance detector while background cleaning removes clutter.
- Future: generate pseudo-labels/clean glyph masks from residuals, train a
  detector on background-cleaned images, and optionally feed the residual mask
  into the matcher/recognizer.
