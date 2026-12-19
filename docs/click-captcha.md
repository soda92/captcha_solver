# Click (graph) CAPTCHA design

> Status: trained YOLO/background/embedder pipeline implemented in
> `clickcaptcha/`; see [atrust-model.md](atrust-model.md) for the current model
> card, checkpoints, training details and validation/retry numbers.
> For the VONE text CAPTCHA see [vone-captcha.md](vone-captcha.md); the two
> sample stores and models are separate and must not be mixed.

aTrust gateways present a photo with several scattered Chinese characters and a
caption at the bottom listing the characters to click, in order:

```
Click in order "通" "忽" "元"
```

The client must submit image-pixel coordinates in that order:

```json
{"coordinates": [[211, 26], [172, 56], [199, 100]], "width": 272, "height": 192}
```

Observed on 玉桥VPN-1 (272×192 JPEG): a photo background, ~6 white/outlined
glyphs rotated slightly, and a black-on-white caption strip at the bottom with
three quoted characters.

## Why the CRNN does not apply

The text model reads one line of 4 characters from a flat background. Here we
need (a) the *instruction* (which characters, in which order) and (b) the
*position* of each requested glyph among distractors. The output is a sequence
of points, not a string.

## Baseline pipeline

1. **Caption parsing.** The caption is high-contrast black text on white. The
   observed gateways ask for exactly three characters, rendered as the three
   trailing glyph-sized components in the bottom strip (instruction text is
   either narrower or merges into a wide group). A future version can OCR the
   instruction with Tesseract (`eng+chi_sim`) to lift the three-glyph
   assumption.
2. **Scene glyph detection.** Threshold on brightness/saturation (glyphs are
   light and outlined) and/or run edge detection; connected components with
   size/aspect filtering gives candidate glyph boxes. Merge stroke fragments
   that belong to one glyph.
3. **Matching.** Crop each quoted glyph from the caption and match it against
   the candidates with rotation/scale-tolerant normalized cross-correlation
   (glyphs are the same font, only rotated/slanted). Pick the best
   non-overlapping candidate per requested glyph, in caption order.
4. **Fallback.** If matching is ambiguous for any glyph, return "no answer" and
   let the client fall back to the interactive dialog. Never submit a partial
   or low-confidence point set.

The original template-matching baseline was replaced by a YOLO11n glyph
detector, fixed-background subtraction and a fine-tuned triplet-loss CNN
embedder. `clickcaptcha/trainer/` trains the synthetic pretrain, real-pair
fine-tune and legacy heatmap detector; the labeler's Train tab runs those jobs.
On the current 328-sample snapshot the calibrated default pipeline reaches
**66.7% exact clicks / 86.3% point accuracy** on the 78-image validation split
(tolerance 15 px, embedder weight `0.15`); details, calibration and experiment
results are in [atrust-model.md](atrust-model.md) and
[atrust-model-improvements.md](atrust-model-improvements.md).

`clickcaptcha/solver.py` implements steps 1–3 with OpenCV (`--extra click`), and
`clickcaptcha/evaluate.py` reports per-point error on an exported dataset. The
labeler's Evaluate/Calibrate tabs run both without leaving the browser, and its
Review tab overlays the solver prediction on each labeled sample with per-point
error, which is the quickest way to see failure modes (e.g. border-clipped
glyphs). Current
result on the two captured samples: 3/3 and 2/3 points within 15 px; the miss
is a glyph clipped by the left image border.

## Dataset

Confirmed answers come from the GUI, but more data can be collected safely:
`vpnc captcha-samples fetch` (vpngui) uses only the anonymous `authConfig` +
`checkCode` endpoints, so it never submits credentials and cannot lock an
account. It enforces a 10 s floor, jitter and a persisted daily cap, and both
fetchers refresh the sid every 60 s (re-authenticating once if the gateway
still answers "会话无效") with a short backoff on failures. Then
`python -m clickcaptcha.labeler --profile <name>` (captcha_solver, `--extra click`)
presents the queue, fetches more on demand (10 s interval + jitter, shared daily
cap) and writes the same store layout. The labeler can pause/resume fetching,
keeps label drafts across a refresh, and offers Auto/Dark/Light themes. Click
mode has a 3× hover magnifier and arrow-key nudging (Shift = 5 px) for precise
points, auto-proposes prompt/target/distractor boxes and has an Edit boxes
review mode (drag/resize/draw, role/order assignment, source→target crop
previews, keyboard shortcuts), Review filters all/verified/unverified/missing
boxes/auto boxes/reviewed boxes and an Edit boxes mode that repairs saved boxes
in place (drag numbered markers to move click points and edit boxes; saves as
`boxes_source: "review"` without redoing the sample). Edit boxes shows a
clear EDIT/DRAW mode banner and cursor, toggles draw mode, removes any selected
box with “− Remove box”/Delete, nudge with arrows (Shift = 5 px), resize with
Ctrl+arrows, cycle prompt/glyph role/order with P/O/T, Tab through boxes
(Label and Review), Ctrl+Z undo in Review, Ctrl+S save, mark all reviewed (A),
hide reviewed (H in Review), and
tracks per-box `reviewed` flags (R key or “Mark reviewed”) shown with ✓; Review
has an “unreviewed glyphs” filter plus “Next unreviewed” and one-click
“Mark reviewed” (or `R`) shortcuts that save all boxes reviewed without entering
edit mode, and solver prediction markers are faint dashed rings so they do not
obscure ground truth.
The accuracy panel can export mismatches as CSV. The **Gallery** tab shows click-sample thumbnails as a grid with box overlays,
filters for unreviewed / reviewed / partially reviewed / missing-boxes, an
icon-button thumbnail size selector (small / medium / large / extra large),
one-click ✓ Mark reviewed (updates the grid live), and Edit actions that jump
straight into Review's box editor. Gallery filter and size preferences are
persisted in localStorage.
Review URLs keep
`?provider=...&tab=review&sha=<image_sha256>` in sync (with a **Copy link**
button) so problematic samples can be shared/reopened directly; a reusable
`PairPreviews` component shows source prompt crops → target glyph crops on both
the Label and Review pages (and updates live while editing).

vpngui writes confirmed answers to
`~/.config/vpngui/captcha-samples/atrust/` (rejected attempts are kept under
`unlabeled/`). Export with:

```bash
python3 scripts/captcha/export_click.py --dest /tmp/click-dataset
```

Output:

```
images/atrust__<sha12>.png        # JPEG data, .png name for the trainer glob
labels.jsonl
```

Each `labels.jsonl` line:

```json
{"image": "images/atrust__0a7f8b710ba1.png",
 "points": [[211, 26], [172, 56], [199, 100]],
 "width": 272, "height": 192,
 "kind": "click", "provider": "atrust",
 "gateway": "https://61.48.74.2:4431", "profile": "玉桥VPN-1",
 "rejected": false}
```

`points` are pixel coordinates in click order. The three clicked points are the
ground truth for matching; caption glyph crops can be derived automatically,
which means the dataset needs no manual labeling beyond using the client.

### Box annotations

Each click record can also carry box annotations alongside `points`:

```json
{"boxes": [
   {"role": "prompt", "order": 1, "box": [125, 168, 146, 182], "source": "caption"},
   {"role": "glyph", "target_order": 1, "box": [195, 12, 227, 40], "angle": -25},
   {"role": "glyph", "box": [130, 83, 152, 103], "source": "detector"}
 ],
 "photo_start": 159, "boxes_source": "review",
 "prompt_chars": ["中", "文", "字"]}
```

Boxes are full-image pixel coordinates `[x1, y1, x2, y2]`; a box may carry
`"reviewed": true` once a human has confirmed/edited it. A `prompt` box is a
glyph in the bottom caption strip (ordered 1..3; tiny quote ticks around the
prompt glyphs are ignored); a `glyph` box with
`target_order` is the scene glyph clicked for that prompt order (plus the
template-match `angle`); a plain `glyph` box is a distractor. `photo_start` is
the top of the caption strip (scene detector crop), `boxes_source` is `auto`
or `review`, and `prompt_chars` is optional OCR ground truth.

The labeler auto-proposes boxes on `/api/propose` (prompt boxes from
`caption_templates`, target boxes from click + `_match_template`,
distractors from `detect_glyphs`); the fast 3-click Save flow stays primary
and the server fills any missing prompt/target boxes on save. Backfill old
samples with:

```bash
uv run --extra click python -m clickcaptcha.labeler.backfill_boxes \
  --provider atrust --samples datasets
```

`datasets/atrust/index.jsonl` (328 samples; 302 fully reviewed, 325 with six
glyph boxes) stores reviewed/cleaned boxes and the live store is kept in sync
with `scripts/bundle_samples.py`. Export YOLO labels + matching crops:

```bash
uv run --extra click python -m clickcaptcha.labeler.export_boxes \
  --provider atrust --dest /tmp/atrust-boxes
```

Add `--reviewed-only` to export only samples whose boxes are all marked
reviewed (useful for clean-data ablations once review coverage grows). Export
always deduplicates nested/overlapping glyph boxes; `--min-glyphs 6 --max-glyphs
6` keeps only samples whose scene labels contain exactly the six expected
glyphs. Clean existing stored boxes in place with
`python -m clickcaptcha.labeler.clean_boxes --provider atrust` (writes an
`index.jsonl.pre-clean` backup).

Output:

```
images/{train,val}/*.jpg       # scene crop above the caption strip
labels/{train,val}/*.txt       # YOLO class 0 = glyph (targets + distractors)
data.yaml                      # one class: glyph
crops/prompt/<sha12>_<order>.png
crops/target/<sha12>_<order>.png
pairs.jsonl                    # matching pairs: source, target, order, angle, optional char
boxes.jsonl                    # boxes + metadata per image
dataset.json                   # counts/summary
```

The prompt role is not a YOLO appearance class: target selection is defined by
the prompt, so the detector learns all scene glyphs (`glyph`) and matching
assigns them to prompt order. `trainer/real_data.py` uses the stored prompt and
target boxes when present (falling back to caption parsing + click points).

### Initial boxes and improving auto-proposals

The Label tab calls `/api/propose` to prefill boxes: prompt glyphs from
`caption_templates`; after clicks, target boxes snap to the nearest YOLO glyph
box (falling back to click + `_match_template`); remaining YOLO scene boxes
become distractors (falling back to the heatmap detector if no YOLO model is
present). `/api/propose` prefers `clickcaptcha/models/atrust_yolo.pt`, then
`atrust_yolo_smoke2.pt`, and reloads the model when its mtime changes. The Label
page toolbar also has a detector-model selector plus **Detect points** and
**Reset detection** buttons: any `clickcaptcha/models/atrust_yolo*.pt` checkpoint
is listed, so copying an experimental checkpoint there (for example
`atrust_yolo_experimental.pt`) lets you try it without replacing the default.
Detect points runs the full YOLO + prompt-matching pipeline and fills the ordered
1,2,3 click points and boxes just like manual clicks; Reset detection clears them.
The matcher blends template correlation with the fine-tuned embedder similarity
when `embedder_ft.pt` exists, and background-cleaned inputs are used automatically
when `atrust_backgrounds.npz` exists. `/api/detect` additionally returns
per-point confidence, row/assignment margins, top candidates, and overlap /
occupancy conflict flags; the Label page colors point markers by confidence
(red / amber / green), shows per-point chips with margins, and saves those
signals in `suggestion_*` metadata. Clicking a point chip (or `C` / Shift+C /
double-clicking a marker) cycles through the top candidate positions and updates
its target box; conflict chips offer a one-click **Fix conflicts** action that
locks the higher-confidence point and moves the lower-confidence one to its next
candidate. Assignment experiment modes `--assignment-mode sum|row_z|row_norm`
are available; `sum` remains best on the current validation split. An ensemble
test (smoke2 + cleanbg union/intersection) did not beat smoke2 on exact clicks,
so it is not enabled by default.
Label click mode accepts at most three points. When a sample saved after model
detection is compared against the saved model suggestion, the Gallery records
`suggestion_outcome` as `accepted` only if all three final points stay within
6 px of their suggested points; moving to another glyph or another part of the
box is `edited` (legacy entries without `suggestion_points` fall back to staying
inside the suggested box ±3 px). Stats and Review re-evaluate stored samples on
read, so later point edits cannot leave a stale `accepted` result; Gallery shows
accepted/edited/manual counts like the VONE accuracy panel.
The same source → target crop row (`PairPreviews.svelte`) is shown on Label and
Review.

### Fixed-background subtraction

See [atrust-background-subtraction.md](atrust-background-subtraction.md): aTrust
uses a handful of fixed background photos, so median background templates plus
residual masking isolate glyphs and improve YOLO recall, template matching and
labeler detection. Build the local template model with
`python -m clickcaptcha.backgrounds build --samples datasets --provider atrust`.

Human-reviewed boxes close the loop: review all boxes in a sample and mark them
✓ (partial samples are not treated as clean detector ground truth because
unreviewed glyphs would become false negatives). Export reviewed samples and
fine-tune the detector:

```bash
uv run --extra click python -m clickcaptcha.labeler.export_boxes \
  --provider atrust --dest /tmp/atrust-yolo-reviewed --reviewed-only

./.venv/bin/yolo detect train data=/tmp/atrust-yolo-reviewed/data.yaml \
  model=clickcaptcha/models/atrust_yolo_smoke2.pt epochs=20 imgsz=416 \
  batch=8 device=cpu fliplr=0.0 flipud=0.0 degrees=15.0
```

Copy the resulting `best.pt` to `clickcaptcha/models/atrust_yolo.pt`; the next
`/api/propose` call uses it automatically. With only a few fully reviewed
samples, use them as clean validation or mix reviewed flags into the full
training set; collect ~50–100+ fully reviewed samples before replacing the
proposal detector in earnest. For clean-background detector retraining use
`scripts/train_clean_background_detector.sh`; all current checkpoints and their
validation metrics are documented in [atrust-model.md](atrust-model.md).

## Model improvement plan

See [atrust-model-improvements.md](atrust-model-improvements.md) for training
cost breakdown, prioritized accuracy experiments and the fixed-split evaluation
protocol.

## Postmortems

- [Gallery Edit opens an empty Review editor for box-less samples](postmortems/2026-12-20-review-edit-empty-boxes.md)
- [Review overlay and pair previews misaligned when width/height metadata is missing](postmortems/2026-12-20-review-overlay-dimensions.md)

## Evaluation

### End-to-end YOLO pipeline

`clickcaptcha.pipeline` evaluates the full detector → prompt matching →
ordered-point path (not just detector mAP), on the deterministic validation
split used by `export_boxes` (`val_fraction=0.2`):

```bash
uv run --extra click python -m clickcaptcha.pipeline \
  --evaluate --provider atrust --split val
```

It reports detector target recall, candidate count, per-point accuracy, exact
click accuracy (every point ≤15 px, order included) and error percentiles. The
labeler's **Evaluate** tab runs the same report via `Evaluate YOLO pipeline
(val)`.

Current default pipeline (`atrust_yolo_smoke2.pt` + background templates +
`embedder_ft.pt` at weight `0.15`, YOLO conf 0.15, imgsz 416) on the current
78-image val split of the 328 snapshot:

- detector target recall: **99.6%** (233/234 targets within 15 px; avg 6 candidates, exact-six 98.7%)
- matching point accuracy: **86.3%** (202/234)
- exact click accuracy: **66.7%** (52/78)
- median point error: **1.4 px** (mean 13.7 px from mismatched assignments)

Retrained 328 detector/embedder candidates and hardness/curvature experiments
did not beat this default (best 51/78) and were not promoted; see
[atrust-model-improvements.md](atrust-model-improvements.md). With 3 total
attempts the estimated all-fail rate is `(1 - 0.667)^3 ≈ 3.7%` (see
[atrust-model.md](atrust-model.md) for the full table and assumptions).

Define per-sample success as: every predicted point lies inside its ground-truth
glyph box (or within a radius such as 12 px), in the correct order. Report
both exact-match rate and "at least N-1 points correct" to distinguish ordering
mistakes from localisation mistakes.

## Integration

The packaged `vpngui-wails` Arch package bundles an ONNX version of this
pipeline and starts it itself over stdin/stdout; no manual helper or environment
variable is needed there. The following local HTTP helper remains available for
development and manual testing with the PyTorch checkpoints. Do not point either
integration at `clickcaptcha/solver.py`, which is the older template matcher:

```bash
./.venv/bin/python -m clickcaptcha.atrust_server --host 127.0.0.1 --port 8099
```

The helper loads the default detector, background templates and embedder once
at startup, exposes `GET /health` and `POST /solve`, and accepts raw image bytes.
It binds only to loopback and does not persist images. A per-image `exec:`
wrapper would reload Torch, Ultralytics and the weights on every attempt, which
is too slow for retries.

Point `vpngui` at the helper and allow one automatic attempt per login before
falling back to the human click dialog:

```bash
VPNGUI_CAPTCHA_CLICK_SOLVER=http://127.0.0.1:8099/solve
VPNGUI_CAPTCHA_CLICK_MAX_AUTO=1
# Optional after calibrating precision by confidence bucket
# (2026-12-20 328 val: 0.60 => ~50% coverage, ~95% precision):
# VPNGUI_CAPTCHA_CLICK_MIN_CONFIDENCE=0.60
```

`vpnc` can use the same endpoint with `--captcha-url` (click answers are the JSON
coordinate object). When the helper is stopped, slow, returns malformed JSON,
cannot solve the image, or falls below the confidence threshold, the client
opens the interactive dialog instead of submitting a guess.

The validation is still experimental: the 66.7% exact-click result is on the
78-image validation split of the 328 snapshot, and model confidence is a
ranking score rather than a calibrated probability. Use a real account
sparingly, prefer `MAX_AUTO=1`, and inspect gateway acceptance before
increasing it.

## Learning resources and public datasets

The aTrust CAPTCHA is a Chinese **“click the characters in order” (文字点选)**
CAPTCHA, so the problem is: prompt parsing → glyph detection → recognition or
matching → ordering. There is **no public aTrust-specific dataset**; the
material below is the closest public equivalent. Use it to pretrain and
fine-tune on the aTrust samples in `datasets/atrust/`.

### Public datasets (closest style)

| dataset | contents |
| :--- | :--- |
| [xinhaojin/click-based-captcha-dataset](https://github.com/xinhaojin/click-based-captcha-dataset) | 4,300 Chinese character click + 2,000 icon click CAPTCHAs; **VOC and YOLO** annotations with splits — best for detector practice |
| [Amort/captcha_chinese_click_1](https://huggingface.co/datasets/Amort/captcha_chinese_click_1) | 451 Chinese click CAPTCHA images |
| [AIDC-AI/Captcha](https://huggingface.co/datasets/AIDC-AI/Captcha) · [AlibabaResearch/captcha-mind](https://github.com/AlibabaResearch/captcha-mind) | ~50k interactive CAPTCHA puzzles across 20 types (including click-order) |
| [ZHEN-04/CaptchaArena](https://huggingface.co/datasets/ZHEN-04/CaptchaArena) | click-order and other interactive CAPTCHA types, plus agent trajectories |
| [MCA-Bench (Kaggle)](https://www.kaggle.com/datasets/luffy798/mca-benchmultimodal-captchas) | multimodal CAPTCHA benchmark |
| [FudanVI/benchmarking-chinese-text-recognition](https://github.com/FudanVI/benchmarking-chinese-text-recognition) | RCTW/CTW/LSVT/MTWI/SCUT-CTW1500 baselines for Chinese scene text (detector/recognizer pretraining) |
| [CTW dataset](https://ctwdataset.github.io/) | 32k images / 1M Chinese character instances |
| [PaddleOCR datasets](https://paddlepaddle.github.io/PaddleOCR/main/en/datasets/datasets.html) | Chinese/English OCR dataset recipes |

Also: [janzd/awesome-scene-text](https://github.com/janzd/awesome-scene-text) (curated papers/resources).

### Reference implementations

| repo | approach |
| :--- | :--- |
| [YoTro/Geetest4_yolov8](https://github.com/YoTro/Geetest4_yolov8) | YOLOv8 detection + TrOCR/PaddleOCR + prompt order |
| [MgArcher/Text_select_captcha](https://github.com/MgArcher/Text_select_captcha) | YOLO `char`/`target` classes + PyTorch recognition + REST API |
| [Moyu-Dev16/CaptchaTrainingCase](https://github.com/Moyu-Dev16/CaptchaTrainingCase) | YOLOv8 + X-AnyLabeling/SAM annotation + export |
| [AaronJny/captcha_detection](https://github.com/AaronJny/captcha_detection) | click-captcha detection solution |
| [nickliqian/darknet_captcha](https://github.com/nickliqian/darknet_captcha) | YOLOv3 click-captcha detection; older but clear |
| [wlkjyh/dianxuan](https://github.com/wlkjyh/dianxuan) | Siamese-network click matching |
| [WindSeason666/Spider_Captcha](https://github.com/WindSeason666/Spider_Captcha) | YOLOv3 + Chinese recognition; ~70k text dataset, ~80% accuracy |
| [52pojie: 点选验证码相似度识别](https://www.52pojie.cn/thread-1888314-1-1.html) | end-to-end similarity approach; references `Siamese-pytorch` |
| [bubbliiiing/Siamese-pytorch](https://github.com/bubbliiiing/Siamese-pytorch) | clean Siamese/triplet implementation |
| [sml2h3/ddddocr](https://github.com/sml2h3/ddddocr) · [dddd_trainer](https://github.com/sml2h3/dddd_trainer) | quick Chinese CAPTCHA OCR baseline; check community forks for 点选 |

### Books, courses, videos

- *Modern Computer Vision with PyTorch* (Ayyadevara & Reddy) — detection,
  segmentation, OCR, metric learning.
- *Dive into Deep Learning* ([d2l.ai](https://d2l.ai/), free; Chinese
  [zh.d2l.ai](https://zh.d2l.ai/)) — vision/detection chapters, with 李沐’s
  Bilibili course.
- *Learning OpenCV 4* (O’Reilly) — classic template matching/features.
- *Deep Learning for Vision Systems* (Elgendy) — intuition.
- *Computer Vision: Algorithms and Applications* (Szeliski, free) — theory.
- Chinese: 《动手学深度学习》《深度学习与计算机视觉》（叶韵）.
- [Stanford CS231n](https://cs231n.stanford.edu/) — CNNs, detection,
  segmentation; [fast.ai](https://course.fast.ai/) — practical DL.
- [PyImageSearch](https://pyimagesearch.com/) — OpenCV/OCR/CAPTCHA;
  [LearnOpenCV](https://learnopencv.com/); [Ultralytics](https://docs.ultralytics.com/);
  [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR).
- YouTube: Aladdin Persson (PyTorch YOLO/detection), Roboflow
  (annotation/training), sentdex, Nicolas Renotte.
- Bilibili/知乎/CSDN search terms: **点选验证码识别**, **YOLOv8 验证码**,
  **孪生网络 验证码**, **文字点选验证码**, **PaddleOCR 教程**.

### Papers

- CRNN (Shi et al. 2015), CRAFT (Baek et al. 2019), DBNet (Liao et al. 2020),
  TrOCR (Li et al. 2021) — detection/recognition.
- FaceNet (Schroff et al. 2015), ArcFace (Deng et al. 2019), “In Defense of the
  Triplet Loss” (Hermans et al. 2017) — metric learning.
- von Ahn et al., *CAPTCHA: Using Hard AI Problems for Security* — background.

### Concrete next experiment for aTrust

1. Train a small **YOLOv8n** on the public Chinese click dataset (one `char`
   class, or `char` + `target` as in MgArcher).
2. Export the 328 aTrust box annotations with `labeler.export_boxes`
   (scene crops above the caption strip, `glyph` class) and fine-tune the
   detector; review auto boxes in the labeler's Edit boxes / Review filters
   first.
3. Crop detected glyphs; try **PaddleOCR** (Chinese) or **TrOCR**; if stylized
   glyphs fail OCR, use the caption glyphs as references with a
   Siamese/ArcFace embedder (the trainer’s triplet pipeline).
4. Parse the prompt strip, match in prompt order, submit centers; evaluate with
   `clickcaptcha.evaluate` (per-point <15 px).
5. Pretrain on the public set + synthetic composites (CJK fonts over random
   photos), then fine-tune on real aTrust labels. More real labels remain the
   main lever.

### Caveats

- Public CAPTCHA datasets/repos are research-oriented and some have unclear
  licenses; use them only on systems you own.
- The aTrust vendor images are proprietary; keep the sample store local and
  avoid publishing more than the sanitized snapshot.
- The public datasets are not aTrust; fine-tune on `datasets/atrust/`.
