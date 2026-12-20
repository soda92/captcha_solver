# captcha_solver

[![CI](https://github.com/soda92/captcha_solver/actions/workflows/ci.yml/badge.svg)](https://github.com/soda92/captcha_solver/actions/workflows/ci.yml)

Toolkit for training and running CAPTCHA solvers used by the VPN clients:

- **Text CAPTCHAs** — a small CRNN (CNN + linear/CTC) trained from scratch with
  PyTorch, exported to ONNX, and shipped as a single-file standalone script.
  Current models cover 4-character alphanumeric CAPTCHAs (VONE / EasyConnect
  portals) and a math-expression variant.
- **Labeling and training UI** — a PySide GUI for sorting raw captures into
  labeled datasets, plus CLI tools for training, evaluation and export.
- **Click (graph) CAPTCHAs** — trained YOLO detector + fixed-background
  subtraction + fine-tuned embedder for the aTrust "click the characters in
  order" CAPTCHA, plus a Flask + Svelte labeling/training UI; see
  [the model card](docs/atrust-model.md) and
  [the design notes](docs/click-captcha.md).

AGPL-3.0-or-later. See [LICENSE](LICENSE).

## How it works

1. Images are converted to grayscale, thresholded against the background
   colour, and resized to a **100×32** canvas (aspect ratio preserved, centred).
2. The CRNN (`solver/ml_solver.py`) reduces the canvas to a 23-step sequence
   over 256 features and predicts one character per step.
3. Training uses `CTCLoss`; inference greedily decodes the argmax sequence
   (CTC blank = `-`).
4. Vocabulary (4 characters, no `0/1/I/O` ambiguity):
   `23456789ABCDEFGHJKLMNPQRSTUVWXYZ`.
   The math variant uses `012345678+-=?` and evaluates the decoded expression.

`model.pth` / `model.onnx` are gitignored; a fresh clone has to train a model or
use a standalone build from a machine that has one.

## Install

Requires Python 3.9+ (pinned in `.python-version`) and [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/soda92/captcha_solver.git
cd captcha_solver
uv sync --no-dev     # inference only (onnxruntime, pillow, numpy)
uv sync --extra click  # + OpenCV for the click-CAPTCHA baseline
uv sync --dev        # training + labeling (torch, torchvision, PySide2)
```

## Solve a CAPTCHA

```bash
# From a file (needs model.onnx in the working directory)
uv run --no-dev python -m solver test_images/W3KY.jpeg

# From stdin, e.g. from a VPN client's captcha hook
uv run --no-dev python -m solver - < captcha.jpeg
```

`--no-dev` keeps the multi-gigabyte torch/CUDA training stack out of the
inference environment.

The standalone build embeds the ONNX model and needs only `onnxruntime` +
`pillow`, no repo layout. Prebuilt scripts and the ONNX models are attached to
[releases](https://github.com/soda92/captcha_solver/releases):

```bash
curl -fsSLO https://github.com/soda92/captcha_solver/releases/download/v0.2.0/standalone_alphanumeric.py
python standalone_alphanumeric.py < captcha.jpeg

# Or build it yourself from a trained model:
uv run python release/build.py alphanumeric   # -> dist/standalone_alphanumeric.py
uv run python release/build.py math           # -> dist/standalone_math.py
```

### Confidence and rejection

Both the CLI and the standalone scripts report the **weakest character
probability** and can refuse uncertain answers:

```bash
uv run --no-dev python -m solver --json captcha.jpeg
# {"answer": "UEPL", "confidence": 0.9977}

uv run --no-dev python -m solver --min-confidence 0.9 captcha.jpeg
# prints "low confidence 0.608 < 0.900" on stderr and exits 1

CAPTCHA_MIN_CONFIDENCE=0.9 python standalone_alphanumeric.py < captcha.jpeg
```

Exit code 1 also covers a missing model. Solver hooks (`--captcha-cmd`,
`exec:` middleware specs, `VPNGUI_CAPTCHA_CLICK_SOLVER`) therefore fall back to
the interactive prompt instead of submitting a guess when the caller checks the
exit status.

Both print only the answer (or an `ERROR…` string) on stdout, which makes them
usable as a solver command for:

- **vpngui / pactun browser middleware**: `exec:python3 /path/standalone_alphanumeric.py`
- **vpnc headless**: `--captcha-cmd "python3 /path/standalone_alphanumeric.py"`
- **vpngui click CAPTCHAs** (coordinates, once a model exists):
  `VPNGUI_CAPTCHA_CLICK_SOLVER=exec:...`

### Guanxin arithmetic CAPTCHA (pure-Go client)

`vpngui`'s 河北冠新 account check runs the math model in pure Go without an
ONNX runtime. Export the weights from `model_math.onnx` after retraining:

```bash
.venv/bin/python scripts/export_go_math_model.py \
  --model model_math.onnx --out ../vpn-gui/pkg/guanxin/captcha_model.bin
```

The same model is embedded in AWC at
`shared/guanxin_auth/captcha/model.onnx`. Note the current `model_math.onnx`
(14 classes) omits the digit `9`; keep the exporter/client mapping in sync if
the model is retrained with the 15-class `MATH_CHARSET` in `solver/vocab.py`.

## Label data and train

Captures are labeled by renaming them `<LABEL>_<n>.jpeg` (the trainer reads the
part before the first `_`). Use the labeling tool instead of renaming by hand:

```bash
uv run python -m labeling_tool   # PySide GUI: sort/skip/label raw captures
```

Datasets in this repo:

| Directory | Contents |
| :--- | :--- |
| `raw_captchas/` | unlabeled portal captures |
| `num_captchas/` | labeled 4-character alphanumeric set |
| `test_images/` | evaluation set, filename = expected answer (gitignored) |
| `num_test_images/` | evaluation set for the math variant (gitignored) |

Model files (`model.pth`, `model.onnx`) and `dist/` are gitignored; train them
locally or build the standalone scripts on a machine that has them.

Then train, export and evaluate in one command:

```bash
uv run python -m trainer --train alphanumeric --eval alphanumeric
uv run python -m trainer --train math --eval math
```

This writes `model.pth`, exports `model.onnx` (or `model_math.*`) and prints
per-image results plus accuracy over `test_images/` (`num_test_images/` for
math). Evaluation alone:

```bash
uv run python -m trainer --eval alphanumeric
uv run python -m trainer.evaluate                      # defaults
```

### Generic profile-driven trainer (for other sites)

`trainer.generic_crnn` is a site-neutral CLI for fixed-length text CAPTCHAs.
Everything site-specific — charset, label length, image size, preprocessing
parameters and exported bundle magic — is passed in a JSON profile from the
caller, so this repository does not need to know the target site:

```bash
uv run python -m trainer.generic_crnn \
  --profile profile.json \
  --data labeled/ \
  --export model.bin \
  --parity-dir parity/
```

Labels are files named `<label>_<suffix>.png`; train/validation/test splits are
derived deterministically from the suffix hash. The command trains the linear
CRNN/CTC model from `solver/model.py`, optionally warm-starts `conv`/`bn` layers
from an existing checkpoint (`--pretrained-conv`), and exports a fused weight
bundle plus optional parity vectors for another-language inference. See the
module docstring for profile fields. This module is intentionally not tied to
the VONE/PHIS/math models above.

## Click (graph) CAPTCHAs

aTrust gateways (for example 玉桥VPN-1) ask the user to click characters in the
order shown by a caption, e.g. `Click in order "通" "忽" "元"` over a photo with
six scattered glyphs. The images are 272×192 JPEG.

An **experimental template-matching baseline** lives in `clickcaptcha/` (needs
`--extra click`):

```bash
uv run --extra click python -m clickcaptcha.solver captcha.jpeg
# {"coordinates": [[206, 22], [171, 55], [193, 95]], "confidence": 0.5, ...}

uv run --extra click python -m clickcaptcha.solver --min-confidence 0.45 captcha.jpeg
```

It parses the caption (the three trailing quoted glyphs), then matches each
caption glyph against the photo with rotation/scale search. On the two captured
samples it is 3/3 and 2/3 points within 15 px; the miss is a glyph clipped by the
image border. Treat it as a starting point, not production quality.

### Collecting and labeling more samples

The aTrust gateway exposes the CAPTCHA image to anonymous sessions, so images
can be fetched **without login attempts** (no password, no failed-login
counter). The vpngui repo ships a deliberately slow fetcher:

```bash
# 1 image at a time, 30–40 s apart, max 200/day, persisted across runs
vpnc captcha-samples fetch --profile 玉桥VPN-1 --count 5 --interval 30s
# -> ~/.config/vpngui/captcha-inbox/atrust/*.jpg
```

Safety properties: only `authConfig` + `checkCode` are called, the interval has
a hard 10 s floor, jitter is added, the daily cap lives in
`fetch-state.json`, and it stops on the first error instead of retrying.

Then label locally (click the characters in the order shown in the caption).
The labeler can fetch on demand, so fetching and labeling form one loop. Its
UI is a Vite/Svelte app served by a small Flask server:

```bash
pnpm --dir clickcaptcha/webui install   # once; approves the esbuild build script
pnpm --dir clickcaptcha/webui build

uv run --extra click python -m clickcaptcha.labeler --profile 玉桥VPN-1 --open
# fetch when <4 queued, >=10 s (+0-3 s jitter) between fetches; daily cap shared
# with `vpnc captcha-samples fetch`; --no-fetch labels existing images only
```

Labels take a few seconds each, so the default 10 s interval and four-image
buffer keep the queue full; the UI shows a cooldown countdown when the gateway
is ahead. The web UI also has:

- **Review**: browse labeled samples with their saved points, overlaid with the
  solver's prediction (orange), per-point errors and confidence; delete or move
  a sample back to the queue for relabeling.
- **Evaluate**: run the solver on the whole dataset in-process.
- **Calibrate**: sweep confidence thresholds, show coverage/precision, and
  write `clickcaptcha/calibration.json` (the solver uses it as the default
  `--min-confidence`).

`uv run --extra click` is still needed for solving/calibration (OpenCV); the
labeling endpoints only need Pillow and Flask.

The labeler writes directly into vpngui's sample store
(`~/.config/vpngui/captcha-samples/atrust/<label>_<sha>.png` + `index.jsonl`),
so the GUI's own sampling and this tool share one dataset. `--mode text`
labels text CAPTCHAs instead. Skipped images move to `inbox/skipped/`.

Evaluate on a vpngui export (from the vpngui repo), or use the Evaluate tab:

```bash
python3 scripts/captcha/export_click.py --dest /tmp/click-dataset
uv run --extra click python -m clickcaptcha.evaluate --dataset /tmp/click-dataset
```

Start the warm local helper for the current detector + embedder pipeline (see
[docs/click-captcha.md](docs/click-captcha.md#integration) for validation and
fallback guidance):

```bash
./.venv/bin/python -m clickcaptcha.atrust_server --host 127.0.0.1 --port 8099
VPNGUI_CAPTCHA_CLICK_SOLVER=http://127.0.0.1:8099/solve VPNGUI_CAPTCHA_CLICK_MAX_AUTO=1 vpngui
```

`vpnc` can target the same endpoint with `--captcha-url`; the JSON carries the
`confidence` field used by the client's threshold. The old
`clickcaptcha/solver.py` entrypoint is the template-matching baseline, not this
pipeline.

## VONE text CAPTCHA solver

See [docs/vone-captcha.md](docs/vone-captcha.md) for the full workflow
(collection, live verification, training, inference and pilot results).

VONE portals use a 200×60 serif text CAPTCHA (mixed case). Its samples live in
`~/.config/vpngui/captcha-samples/vone/` (kind `text`) and are **never mixed**
with the PHIS/EasyConnect captures in `raw_captchas/`/`test_images/` — different
font, alphabet and colour scheme.

Collect more through the labeler in text mode (anonymous VONE `/vone/login/gid`,
legacy TLS, 10 s interval + 0–2 s jitter, three-image buffer, daily cap). One
process can serve both stores with a provider selector in the header
(`--account atrust=... --account vone=...`):

```bash
uv run --extra click python -m clickcaptcha.labeler \
  --provider vone --profile 大红门Vone-AI6 --mode text --open
```

Labeler UI: `Enter` saves the code, drafts (typed code or clicked points)
survive a refresh, `S` skips, `Ctrl+Z` undoes clicks and `?` shows the
shortcuts. The header can pause/resume fetching (showing the next-fetch
countdown), and the theme selector offers Auto/Dark/Light. Review shows the
model's reading for text samples and can replace an unverified label with it;
verified samples are locked.

Labels can be **verified live** with the "Verify with gateway" checkbox. The
gateway validates the CAPTCHA before the credentials and returns
`Ret=-40018 / 验证码输入错误` for a wrong answer, so verification uses a
throwaway account: any other authentication error means the CAPTCHA was
accepted. Verified samples get `verified: true` in `index.jsonl`. Each fetch
stores its `cgid` cookie in the inbox index, so any buffered image can be
verified (not just the newest one). Each check counts as a login attempt — use
it sparingly.

Verified live against `大红门Vone-AI6`: `CLpy` was accepted and stored,
`AAAA` was rejected with `验证码输入错误`.

Train the CRNN with:

```bash
uv run --no-dev python -m clickcaptcha.trainer.train_vone --epochs 60
```

VONE accepts CAPTCHA answers **case-insensitively**, so training uppercases
labels and uses the 36-character alphabet `0-9A-Z` (`--case-insensitive`).
It still treats `0/O` and `1/l/I` as **distinct**, so those remain separate
classes (`l` folds to `L`, but `1` does not). The model is a conv stack +
**BiLSTM** head on the native **200×60** image (no 32px squash). It writes
`clickcaptcha/models/vone.pth` plus metrics JSON, reporting validation
**character accuracy** and exact match.

The 5k–10k figure in the design notes comes from the PHIS profile; VONE looks
far easier. With 263 case-insensitive samples (PHIS conv init, 300 epochs) the
BiLSTM reaches **86.5% val exact / 96.6% char**; greedy and the 4-character
beam decoder agree. **Live gateway acceptance: 26/30 = 86.7%** (zero connection
errors), matching validation; with three retries that is ~99.8% per login if
independent. The labeler's live panel is ~96% exact on the newest samples. See
[docs/vone-captcha.md](docs/vone-captcha.md).

### Fixed-background subtraction

aTrust uses a small set of fixed background photos. The background model
clusters them by thumbnail, reconstructs each background with a per-pixel
median, and replaces non-glyph pixels with gray before detection/matching so
glyphs stand out cleanly. Build the local model from the bundled snapshot:

```bash
uv run --extra click python -m clickcaptcha.backgrounds build \
  --samples datasets --provider atrust
```

See [docs/atrust-model.md](docs/atrust-model.md) for the current aTrust
pipeline checkpoints, training commands, validation metrics and retry
estimates, and
[docs/atrust-background-subtraction.md](docs/atrust-background-subtraction.md)
for background-subtraction details and ablations.

## Bundled sample datasets

`datasets/` is a sanitized snapshot of the local vpngui stores, so a clone can
train and evaluate without collecting first:

| dir | provider | samples |
| :--- | :--- | :--- |
| `datasets/vone/` | VONE text | 446 (400 gateway-verified) |
| `datasets/atrust/` | aTrust click | 328 |

The layout matches `~/.config/vpngui/captcha-samples/<provider>/`
(`<label>_<sha12>.png` + `index.jsonl`). Use it in place:

```bash
uv run --no-dev python -m clickcaptcha.trainer.train_vone \
  --samples datasets --provider vone
uv run --extra click python -m clickcaptcha.labeler \
  --provider atrust --samples datasets --no-fetch
```

Gateway/profile fields are stripped. Keep `datasets/` a small snapshot (binary
history grows); see [datasets/README.md](datasets/README.md).

## Training the click embedder and detector

The trainer learns glyph matching from synthetic caption/scene triplets (CJK
fonts, photo crops from your samples), fine-tunes on your labels, and can train
a small heatmap detector. Three evaluation levels are reported:

1. **Three-way matching** — each of the three caption glyphs must pick its own
   clicked scene patch among the three (no detector).
2. **Detector recall** — how often a clicked glyph center is found by the
   synthetic heatmap detector (and how many candidates it returns).
3. **End-to-end** — detector candidates + embedding assignment, scored as
   ordered points within a tolerance.

```bash
uv pip install --index-strategy unsafe-best-match \
  --index-url https://download.pytorch.org/whl/cpu \
  --extra-index-url https://pypi.org/simple \
  -r requirements-train.txt

# 1. synthetic pretraining
uv run --no-dev python -m clickcaptcha.trainer.train --steps 1500
# 2. fine-tune on labeled pairs (writes embedder_ft.pt)
uv run --no-dev python -m clickcaptcha.trainer.train --steps 0 \
  --init clickcaptcha/models/embedder.pt --real-steps 600 \
  --out clickcaptcha/models/embedder_ft.pt
# 3. synthetic detector (writes detector.pt)
uv run --no-dev python -m clickcaptcha.trainer.train_detector --steps 600
# 4. end-to-end evaluation
uv run --no-dev python -m clickcaptcha.embed_solver --evaluate --tolerance 20
```

The labeler's **Train** tab runs all three training modes in the background and
streams the log.

Pilot results on the captured 玉桥VPN-1 data (labels grew from 93 to 133 during
these runs, so treat cross-row comparisons as approximate):

| stage | metric |
| :--- | :--- |
| synthetic embedder (1500 steps) | 3-way point accuracy 54.7% (pixel baseline 32.4%), exact 10.7% |
| + real fine-tune (600 steps, 93 labels) | validation 81.5% point / 44.4% exact |
| detector: synthetic then fine-tuned on clicks (400 steps) | **93% recall** @ 14 candidates (threshold 0.1); 82% @ ~5 candidates (0.2) |
| aligned fine-tune (800 steps, positives cropped at detector centers) | validation 77.8% point / 54.2% exact |
| end-to-end (detector + embedder) | 15.4% exact (20/130) vs 12.8% template baseline (17/133) |

The embedding works in isolation after fine-tuning (54% exact three-way on
held-out detector-aligned crops), and end-to-end finally edges past the template
baseline — but only by ~2 points, well within noise on this dataset. Detector
recall (82–93% depending on candidate budget) and assignment ambiguity remain
the bottlenecks; more labels and a better candidate/localisation stage are the
next levers, not more embedding capacity. Treat the Train
tab and these scripts as an experiment console until the dataset reaches a few
hundred labels and detection improves.

## Project layout

```text
solver/            CRNN, ONNX runtime, preprocessing, standalone entry point
trainer/           train / export / evaluate (+ math variants), CLI in __main__
labeling_tool/     PySide labeling GUI (__main__ entry point)
clickcaptcha/      click-CAPTCHA tools: solver, evaluator, trainer, labeler
  labeler/         config / store / fetch / evaluation / web / cli modules
  trainer/         click embedder/detector + VONE text CRNN, training/evaluation
  embed_solver.py  end-to-end detector + embedding matching (experimental)
  webui/           Vite + Svelte labeling UI (build with pnpm)
release/build.py   embeds model.onnx into a single-file script
raw_captchas/      unlabeled captures
num_captchas/      labeled alphanumeric dataset
test_images/       evaluation images (label = filename)
docs/              design notes (click + VONE CAPTCHA)
```

## Development

```bash
uv run ruff check .          # lint
uv run python -m compileall solver trainer labeling_tool
uv run python -m unittest discover -s tests -v
uv run python tests/eval_smoke.py   # needs model.onnx
```

CI (`.github/workflows/ci.yml`) runs the compile check, unit tests, suspicious-
construct linting, and downloads the released `model.onnx` to enforce an 85%
accuracy floor on the eight images in `tests/data/`. The current model scores
36/37 (97.3%) on the larger local `test_images/` set.

Notes and known limitations:

- The model assumes exactly four characters; variable-length decoding exists
  but the datasets are all 4-character.
- Confidence is the weakest character probability; it is useful as a
  rejection threshold but is not calibrated. The math variant reports the
  confidence of the decoded expression, not of the evaluated result.
- The click CAPTCHA baseline is experimental (two samples, template matching);
  a trained detector/embedder is the intended upgrade once more data exists.
- Old `train.sh`, `templates/` and `GEMINI.md` are leftovers from earlier
  template-matching experiments and are not used by the current pipeline.
