# Click (graph) CAPTCHA design

> Status: experimental template-matching baseline implemented in `clickcaptcha/`.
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

Metric-learning (a small CNN embedding trained with triplet loss on
caption-glyph vs scene-glyph pairs) is the natural upgrade if template matching
is not robust enough. `clickcaptcha/trainer/` now implements that pilot
(synthetic triplets from CJK fonts + photo crops, CPU training, three-way
real-label evaluation); the labeler's Train tab runs it. Synthetic pretraining
reaches 54.7% three-way matching; fine-tuning on labeled pairs lifts held-out
validation to ~78–82% point (54% exact) once positives are cropped at detector
centers. A synthetic heatmap detector fine-tuned on clicks reaches 82–93% recall
depending on the candidate budget. End-to-end now edges past the template
baseline (15.4% vs 12.8% exact), but only marginally: localisation and
assignment, not embedding capacity, are the remaining blockers.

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
points, Review filters all/verified/unverified, and the accuracy panel can
export mismatches as CSV.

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

## Evaluation

Define per-sample success as: every predicted point lies inside its ground-truth
glyph box (or within a radius such as 12 px), in the correct order. Report
both exact-match rate and "at least N-1 points correct" to distinguish ordering
mistakes from localisation mistakes.

## Integration

`vpngui` and `vpnc` already accept solver commands:

- GUI: `VPNGUI_CAPTCHA_CLICK_SOLVER=exec:python3 /opt/click-solver/solve.py`
- `vpnc`: `--captcha-cmd "python3 /opt/click-solver/solve.py"` (click answers
  must print the JSON coordinate object on stdout)

A solver should print the coordinate JSON and exit non-zero on failure so the
client falls back to the interactive dialog.
