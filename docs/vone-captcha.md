# VONE text CAPTCHA

> Status: labeler, live verification and a BiLSTM trainer are implemented
> (`clickcaptcha/`); the model is a **pilot** until the sample store grows.
> Last updated: 2026-12-19.

VONE portals (金万维/TopSec) show a 200×60 PNG text CAPTCHA: four characters on
a white background, one random foreground colour (red/blue/pink/magenta),
thin strike-through lines, slight rotation/overlap.

- **Charset**: digits + ASCII letters.
- **Case**: the gateway accepts answers **case-insensitively** (`CLpy` = `clpy`).
- **Ambiguous glyphs are distinct**: `0≠O`, `1≠l≠I`. Do not fold them; the
  gateway does not. `l` still folds to `L` because of the case rule.
- **Length**: 4 characters.

Never mix VONE samples with the PHIS/EasyConnect captures
(`raw_captchas/`, `test_images/`): different font, alphabet, colour and size.

## Sample store

```
~/.config/vpngui/captcha-samples/vone/
  <label>_<sha12>.png
  index.jsonl
```

Each `index.jsonl` line records `provider`, `gateway`, `kind:"text"`, `label`,
`image_sha256`, `width`/`height`, `captured_at`, `source`, and optionally
`verified: true`. Legacy entries without `kind` count as text.

## Collecting

The CAPTCHA image is anonymous: `GET https://<gateway>:1443/vone/login/gid`
(legacy TLS 1.0, proxy bypass, `DEFAULT@SECLEVEL=0`). The labeler drives it:

```bash
# VONE alone
uv run --extra click python -m clickcaptcha.labeler \
  --provider vone --profile 大红门Vone-AI6 --mode text --open

# VONE + aTrust in one site (provider selector in the header)
uv run --extra click python -m clickcaptcha.labeler \
  --account atrust=玉桥VPN-1 --account vone=大红门Vone-AI6 \
  --provider-max atrust=100 --provider-max vone=400 \
  --port 8765 --open
```

- 10 s interval + 0–2 s jitter, a three-image buffer and a persisted daily cap.
- On fetch failures it backs off 30 → 60 → 120 → … up to 300 s and drops the
  stale TLS session (`RemoteDisconnected` is usually IP throttling).
- The header can pause/resume fetching and shows the next-fetch countdown.

Text mode keys: `Enter` saves, `S` skips, `?` shows help. Typed codes and
clicked points are drafted per image in `localStorage`, so a refresh keeps them.

## Live verification

The gateway validates the CAPTCHA **before** the credentials, so no real
account is needed:

1. `POST /vone/login/auth_param` (same session as the image's `cgid`).
2. `POST /vone/login/user_pswd` with `U=captcha-verify`, a dummy password and
   `Gid=<answer>`.

- `Ret=-40018` / `验证码输入错误` → the CAPTCHA is wrong.
- Any other authentication error → the CAPTCHA was **accepted** (the account
  does not exist).

Each fetch stores its `cgid` in the inbox index, so any buffered image can be
verified later in a fresh legacy-TLS session. With the labeler's
"Verify with gateway" checkbox, rejected answers stay on screen for correction;
accepted ones are saved with `verified: true`. Verified labels are locked in
Review.

**Caution**: every check is a login attempt. A burst of wrong answers can get
the IP throttled (the gateway closes connections), so verify only samples you
care about. The dummy account never creates a session or tunnel.

## Training

```bash
uv run --no-dev python -m clickcaptcha.trainer.train_vone \
  --epochs 400 --batch 16 --case-insensitive \
  --img-width 200 --img-height 60 --arch bilstm \
  --init model_phis.pth        # optional: conv/BN warm start
```

- **Native 200×60** input. The old 100×32 / 32px-high squash lost thin lines
  and rotation detail.
- **BiLSTM head** (`CRNNBiLSTM`). The linear-only `CRNN` frequently collapsed
  to blank/fixed output under CTC at this data size.
- **Case-insensitive**: labels are uppercased; 37 output classes
  (blank + `0-9A-Z`). `0≠O`, `1≠l` still hold.
- `--augment` adds rotation/scale/contrast. It is optional; the successful
  pilot ran without it.
- The best checkpoint is chosen by **validation character accuracy**, not exact
  match — exact stays at 0 early, which previously caused the epoch-1/all-blank
  model to be saved.
- The checkpoint records `state_dict`, `charset`, `classes`, `arch`,
  `img_width`, `img_height` and `metrics` (including the validation SHA list).
  `--export` writes ONNX with the same input shape.
The labeler's Train tab groups jobs by solver: **Train VONE (text)** is the only
one that trains this model; the other three (pretrain / fine-tune / detector)
belong to the aTrust click CAPTCHA. “steps” is epochs for VONE.

- **Fixed-length decoding**: the deployed decoder is a CTC prefix beam search
  with a hard 4-character cap (`ctc_prefix_beam_decode`), because greedy CTC
  drops characters (the dominant failure). `--beam-eval` (on by default) records
  `beam_exact` / `beam_char_accuracy` in the metrics JSON.
- **Confidence**: the beam decoder also returns a normalised log-probability and
  the margin to the runner-up, so the client can abstain on low-confidence
  answers instead of submitting them.
- **Checkpoint safety**: saving a new model copies the previous one to
  `vone.prev.pth` / `vone.prev.json` first.

### Results (2026-12-13)

The store grew from ~180 samples during the first pilots to **263 (243
verified)** for the 300-epoch run:

| run | val char | val exact |
| :--- | :--- | :--- |
| BiLSTM, 200×60, case-insensitive, 50 epochs (pilot) | 93% | 74% |
| BiLSTM, 200×60, 36 classes, 400 epochs, no init | ~80% | 43–49% |
| same + `--init model_phis.pth`, stopped at epoch 65 | 91% | 69% |
| earlier 48.6%-greedy checkpoint, **beam-4 decode** | 90% | 71% |
| **BiLSTM, 300 epochs, PHIS init, 263 samples** | **96.6%** | **86.5%** |

The current checkpoint is the last row. Greedy and 4-character beam decoding
both give **86.5% exact**; the labeler's live panel scored ~96% exact on the
newest 25 samples. Beam decoding remains as a guard against dropped characters
(the earlier checkpoint needed 71.4% vs 48.6%). On the 35-image pilot, the top
50% by beam confidence were 100% exact; recheck the threshold on more data.

**Live gateway acceptance (2026-12-13): 26/30 = 86.7%** (95% CI ~70–95%), with
zero connection errors at 12 s spacing. It matches the 86.5% validation result.
The pure-Go VONE2 `crnn_conv` solver repeated **26/30 = 86.7%** in the
2026-12-19 live test; see
[`vone-architecture-comparison.md`](vone-architecture-comparison.md).
The confidence buckets were not discriminative on this sample (high 22/26,
medium 1/1, low 3/3), so do not gate auto-submit on the current thresholds.
With three fresh-captcha retries, 86.7% per attempt is ~99.8% per login *if the
attempts are independent*; measure longer before relying on that.

Run the polite measurement runner (each submission is a login attempt):

```bash
uv run --extra click python -m clickcaptcha.measure_vone --count 30
```

The 5k–10k figure in the vpngui notes came from the PHIS profile and is **not**
a VONE requirement — a few hundred verified samples are enough to be useful.

### Architecture comparison and Go prototype (2026-12-19)

The store reached **369 samples (336 gateway-verified)**. `compare_vone.py`
runs both architectures on identical verified splits, seed, preprocessing and
PHIS warm start without touching production `vone.pth`:

```bash
./.venv/bin/python -m clickcaptcha.trainer.compare_vone \
  --samples datasets --verified-only --epochs 150 --seeds 0,1
```

Pilot (269 train / 67 val, case-insensitive 200x60, 150 epochs, lr 1e-3):

| arch | seed | greedy exact | char | beam-4 exact | beam-4 char | params | ONNX size | CPU ms |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CRNN | 0 | 77.6% | 94.0% | **91.0%** | **97.8%** | 398k | 1.52 MB | 2.65 |
| CRNN | 1 | 0.0% | 6.3% | 0.0% | 3.7% | 398k | 1.52 MB | 2.69 |
| BiLSTM | 0 | 85.1% | 96.3% | 92.5% | 97.8% | 794k | 3.03 MB | 3.65 |
| BiLSTM | 1 | 82.1% | 94.8% | 89.6% | 97.4% | 794k | 3.03 MB | 3.58 |

Linear CRNN seed 0 matches BiLSTM with half the weights, but seed 1 collapsed
to near-blank output. The earlier `--augment --lr 3e-4` stabilization attempt
overfit (best val char 74%, exact 30%); augments convert binary images to
grayscale while validation stays binary, so avoid `--augment` for now.

Stability follow-up without augmentation (seed 1, 120 epochs):

| config | val char | greedy exact | beam-4 exact | beam-4 char |
| :--- | ---: | ---: | ---: | ---: |
| CRNN lr 5e-4 | collapsed | 0% | 0% | 0% |
| CRNN lr 3e-4 | 90.3% | 68.7% | 77.6% | 92.5% |

Lowering the learning rate avoids the blank collapse, but at 120 epochs it
still trails the seed-0 lr 1e-3 run (91.0% beam exact / 97.8% char). The
unidirectional GRU head (`--arch gru`) is the next middle-ground candidate.

**Pure-Go implementation**: `vpn-gui/pkg/voneocr` embeds the exported stable
`crnn_conv` weights (VONE2 format from `scripts/export_go_vone_model.py`) and
runs Pillow-matching preprocessing, Conv/ReLU/MaxPool, LayerNorm,
depthwise/pointwise Conv1d residual head, Linear, LogSoftmax and CTC prefix
beam search (`beam=24`, hard length 4) in pure Go. The package also still
supports VONE1 linear weights; `cmd/vonesolve` exposes the same model on
stdin/stdout for `--captcha-cmd` and live tests.

On the 396-image snapshot, Go and Python ONNX produce **396/396 identical
answers** (~102 ms/image CPU). See
[`vone-architecture-comparison.md`](vone-architecture-comparison.md) for all
architecture results, stability diagnostics, and live-gateway measurements.

## Inference

`clickcaptcha/labeler/evaluation.py:predict_text_sample` loads the checkpoint
(cached by file mtime), preprocesses with the recorded image size, runs the
model, beam-decodes, and compares case-insensitively with the stored label. The
labeler's Review tab shows the model's reading and can replace an **unverified**
label with it.

The labeler also records the model's suggestion when you save a text label. The
Label tab has a collapsible **Model accuracy** panel: exact / character accuracy
over the latest N samples, confidence buckets, and a prediction-vs-label table.
`assisted` marks labels that started from the suggestion (excluded from the
unassisted metric). Older samples are scored on demand (cached), so the measured
accuracy reflects the current model.

## Client integration / Windows packaging

The model runs without PyTorch: export ONNX plus a JSON sidecar, then use
`solver/vone_standalone.py` (onnxruntime + numpy + Pillow).

```bash
uv run python -m solver.export_vone \
  --checkpoint clickcaptcha/models/vone.pth --out dist/vone.onnx
# dist/vone.onnx + dist/vone.onnx.json (charset, 200x60, arch)

pip install onnxruntime numpy pillow
python solver/vone_standalone.py < captcha.png          # plain text
python solver/vone_standalone.py --json < captcha.png   # {"text","confidence"}
```

- **vpnc**: `--captcha-cmd "python C:\vpngui\vone_standalone.py"` — the PNG is
  on stdin and the first stdout line is the answer (2-minute timeout;
  `AutoCaptcha` enables automatic re-login). The client retries **CAPTCHA
  rejections only**, up to 3 answers with a fresh image each; wrong credentials
  stop immediately (`legacy-vpn-improved/pkg/client`).
- **Wails**: `VPNGUI_CAPTCHA_TEXT_SOLVER=exec:python C:\vpngui\vone_standalone.py --json`
  and `VPNGUI_CAPTCHA_TEXT_MIN_CONFIDENCE=0.5`. The app and the elevated helper
  try the solver before the modal; errors/low confidence fall back to it.
- **Windows one-file build**: `scripts/package_vone_solver.ps1` runs PyInstaller
  `--onefile` and copies `vone.onnx` + `vone.onnx.json` next to
  `vone-solve.exe`. PyTorch is not needed on the worker.
- **Arch package**: the model/sidecar are bundled under
  `vpn-gui/packaging/arch-wails/vone/`. After retraining, refresh them with
  `scripts/sync_arch_package_solver.sh`, bump `pkgrel`, and rebuild.
- **Keep the verified data**: `measure_vone --save-samples` stores each
  gateway-accepted answer as a `verified` sample (marked `assisted`) so the next
  training run sees it.

Each wrong CAPTCHA on a real login counts toward `login_err_num`, so keep the
retry budget and use a low-risk account for the first live tests.

## Gotchas / decisions

- Use the **native 200×60** image, not 100×32.
- Keep `0/O` and `1/l/I` as separate classes even though humans mix them up.
- Case-insensitive answers, but the *training* labels are uppercased.
- Don't reuse PHIS samples, thresholds or dataset-size targets blindly.
- Live verification is polite but each check is a login attempt.

## Next steps

1. Keep collecting and verifying (the labeler is the bottleneck).
2. Retrain with `--init`, then measure val exact again.
3. Wire the checkpoint (with charset/image-size sidecar) and the beam-4
   confidence threshold into the vpngui/vpnc solver hooks with a retry budget.
4. Measure live acceptance with the dummy-account verification trick.
5. Package for the Windows PAS worker (ONNX + onnxruntime or a Python sidecar).
