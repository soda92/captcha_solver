# VONE architecture comparison

Status snapshot: 2026-12-19. Production `clickcaptcha/models/vone.pth` remains
the stable BiLSTM model; the Go runtime prototype uses the stable
`crnn_conv` model exported as VONE2.

## Head-to-head summary

| Model | Beam-4 exact | Beam-4 char | Params | ONNX | Init-seed stable? |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **BiLSTM** (production, 2 seeds avg) | **91.0%** | **97.6%** | 793,573 | 3.03 MB | Yes |
| **VONE1 linear CRNN** (best seed 0) | **91.0%** | **97.8%** | 398,309 | 1.52 MB | No — seed 1 collapses (`WL`) |
| **VONE2 crnn_conv** (2 inits avg, dropout 0) | **83.1%** | **94.0%** | 465,637 | 1.78 MB | Yes |

Latest VONE2 gap vs BiLSTM: **~7.9 points lower beam-4 exact**, **~3.6 points
lower beam-4 char**. VONE2's earlier dropout-0.1 run on the 67-image snapshot
was 83.6% / 95.2%, so the gap is consistent. BiLSTM's numbers are from the
336-based 67-image validation split; VONE2's latest numbers are from the
396-based 71-image split.

## Method

All runs use the same preprocessing and evaluation rules:

- Native **200×60** VONE PNGs, grayscale + dominant-background threshold +
  nearest resize.
- Case-insensitive 37-class labels: blank + `0-9A-Z` (`0≠O`, `1≠L≠I`).
- PHIS Conv/BN warm start (`model_phis.pth`).
- Best checkpoint selected by validation character accuracy; metrics also
  report fixed-length beam-4 exact/char accuracy (`beam=24`, `max_len=4`).
- Exact validation image hashes are checked per split seed by `compare_vone.py`.

`--seed` originally controlled both the train/val split and weight
initialization. Later runs separate them with `--split-seed` / `--init-seed`
so collapse causes can be isolated.

## 1. Pilot: CRNN vs BiLSTM (336 verified snapshot)

269 train / 67 val, 150 epochs, batch 16, lr `1e-3`, no augmentation.

| arch | seed | greedy exact | char | beam-4 exact | beam-4 char | params | ONNX | CPU ms |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CRNN (linear) | 0 | 77.6% | 94.0% | **91.0%** | **97.8%** | 398,309 | 1.52 MB | 2.65 |
| CRNN (linear) | 1 | 0.0% | 6.3% | 0.0% | 3.7% | 398,309 | 1.52 MB | 2.69 |
| BiLSTM | 0 | 85.1% | 96.3% | 92.5% | 97.8% | 793,573 | 3.03 MB | 3.65 |
| BiLSTM | 1 | 82.1% | 94.8% | 89.6% | 97.4% | 793,573 | 3.03 MB | 3.58 |

Linear CRNN seed 0 matched BiLSTM, but seed 1 collapsed to a fixed `"WL"`
output with ~96% blank frames.

## 2. Seed diagnostic (40 epochs, linear CRNN, lr 1e-3)

| split seed | init seed | greedy exact | char | beam-4 exact | beam-4 char | result |
|---:|---:|---:|---:|---:|---:|---|
| 0 | 0 | 74.6% | 93.3% | 83.6% | 95.5% | OK |
| 0 | 1 | 0.0% | 6.3% | 0.0% | 6.3% | collapse (`WL`) |
| 1 | 0 | 77.6% | 93.3% | 85.1% | 96.3% | OK |
| 1 | 1 | 0.0% | 6.3% | 0.0% | 3.7% | collapse (`WL`) |

Conclusion: collapse is driven by **initialization / training RNG**, not the
train/val split. Diagnostics also record `prediction_samples` and blank-frame
fraction when validation char accuracy is below 20%.

## 3. Stabilization attempts

| config | snapshot | run | beam-4 exact | beam-4 char | result |
| :--- | :--- | :--- | ---: | ---: | :--- |
| CRNN lr `1e-3` | 336 verified | split 0 / init 1 | 0.0% | 6.3% | collapse (`WL`) |
| CRNN lr `5e-4` | 336 verified | split 0 / init 1 | 0.0% | 0.0% | collapse |
| CRNN lr `3e-4`, 120 ep | 336 verified | split 0 / init 1 | 77.6% | 92.5% | stable, undertrained |
| CRNN lr `1e-3`, warmup 15 | 336→396* | split 0 / init 0 | 82.1% | 94.0% | stable |
| CRNN lr `1e-3`, warmup 15 | 396 verified | split 0 / init 1 | 0.0% | 4.2% | still collapses (`WL`) |
| CRNN `--augment`, lr `3e-4` | 336 verified | split 0 / init 0 | — | 74% char best | overfit; augmentation fixed later |
| GRU lr `1e-3`, 150 ep | 336 verified | split 0 / init 1 | 0.0% | 4.1% | collapse (`WL`) |
| `crnn_conv` dropout 0.1 | 336 verified | split 0 / init 0,1 | 82.1% / 85.1% | 94.8% / 95.5% | **stable both** |
| `crnn_conv` dropout 0.0 | 396 verified | split 0 / init 0,1 | 83.1% / 83.1% | 93.7% / 94.4% | **stable both** |

\* Snapshot was refreshed between the two runs of this entry, so compare its
rows separately (the dataset-fingerprint guard now rejects mid-run changes).

Notes:

- Linear CRNN `--augment` originally transformed binary images into grayscale
  while validation stayed binary; augmentation now re-binarizes
  (`vone_data.py`). It has not been re-evaluated on the stabilized head yet.
- Unidirectional GRU at lr `1e-3` also collapsed, so it did not solve the
  stability problem by itself.
- Linear CRNN warmup alone helped init 0 but did not prevent init 1 collapse.

## 4. `crnn_conv` head

`crnn_conv` adds a lightweight temporal head after the 4-layer CNN:

```text
CNN (T=50, C=256)
  → LayerNorm(256)
  → depthwise Conv1d(256, k=3, pad=1)
  → pointwise Conv1d(256 → 256, k=1)
  → ReLU
  → residual add
  → Linear(256 → 37)
  → LogSoftmax
```

- Params: **465,637** (vs 793,573 BiLSTM)
- ONNX size: **1.78 MB** (vs 3.03 MB BiLSTM)
- CPU PyTorch latency: ~8 ms (vs ~3.6 ms BiLSTM)
- Stable across split/init seeds tested; no CTC collapse observed.

Accuracy at 100 epochs is ~83% beam exact / ~94% char, below BiLSTM's ~91% /
~97.6%, but it is the only compact Go-feasible architecture that stayed stable
across init seeds in these experiments.

## 5. Pure-Go export and cross-check

`scripts/export_go_vone_model.py` now exports both formats:

- **VONE1** — linear CRNN (4× Conv + Linear + LogSoftmax)
- **VONE2** — `crnn_conv` (4× Conv + LayerNorm + depthwise/pointwise Conv1d +
  residual + Linear + LogSoftmax)

The active embedded model in `vpn-gui/pkg/voneocr/vone_crnn.bin` is the
`crnn_conv` checkpoint `compare-crnn_conv/vone_crnn_conv_split0_init1.pth`
(validated: beam exact 83.1%, beam char 94.4% on 71 validation images).

Cross-check on the full 396-image snapshot (including training images):

- Go ↔ Python ONNX answers: **396/396 identical**
- Go vs stored labels: **377/396** exact (full snapshot includes training data)
- Pure-Go CPU latency: **~102 ms/image** (16-core Linux desktop)

Go inference implements `LayerNorm`, depthwise/pointwise `Conv1d`, residual
`Add`, ReLU, Linear, LogSoftmax and CTC prefix beam search (`beam=24`,
`max_len=4`).

## 6. Live gateway test

Run politely (each verification is a real login attempt; 12 s + jitter spacing):

```bash
# build pure-Go solver
(cd ../vpn-gui && go build -o /tmp/vonesolve ./cmd/vonesolve)

./.venv/bin/python -m clickcaptcha.measure_vone \
  --count 30 --interval 12 --jitter 3 \
  --solver-cmd /tmp/vonesolve
```

- `--save-samples` (default on; disable with `--no-save-samples`) stores
  gateway-accepted answers as verified samples.
- `--save-rejected` (default on; disable with `--no-save-rejected`) copies
  rejected captcha images into the labeler VONE inbox
  (`captcha-inbox/vone/`) with `source: "live-measure-miss"` and the model's
  predicted code, so they can be manually relabeled in the WebUI. They appear
  as `no verify` images because their original `cgid` is gone; saving them
  produces unverified training labels.

### Live result (2026-12-19, pure-Go VONE2)

30 fresh captchas, 12 s interval + 0–3 s jitter, **26 accepted / 30 = 86.7%**
(0 gateway errors). This matches the earlier BiLSTM live measurement
(26/30 = 86.7% on 2026-12-13), despite the lower offline validation score.

| confidence bucket | rows | accepted | rate |
| :--- | ---: | ---: | ---: |
| high (`>= -0.45`) | 25 | 24 | 96.0% |
| medium (`[-0.7, -0.45)`) | 2 | 2 | 100% |
| low (`< -0.7`) | 3 | 0 | 0% |

All four misses were low/marginal confidence (`-0.11`, `-1.361`, `-1.831`,
`-2.209`); the three low-confidence rows were all wrong. This supports
abstaining/retrying on low confidence rather than auto-submitting, though the
sample is small (30) and the high-confidence miss shows a threshold is not
foolproof. The 26 accepted answers were saved as verified samples. This run
started before `--save-rejected` existed, so its 4 misses were not retained;
future runs keep rejected captchas in the labeler inbox by default.

### Relabeling rejected captchas in the WebUI

- **In-place live verification rejection** (Label/Queue tab with "Verify with
  gateway" checked): the backend rejects the code with HTTP 400 and does not
  save the sample; the image remains current in the UI with the error shown.
  Correct the code in the input and submit again before the 120 s `cgid` TTL
  expires. If the TTL has expired, save an unverified label or fetch a fresh
  image.
- **Live measurement misses**: use `--save-rejected` to place them in the VONE
  inbox, then label them normally in the WebUI (Queue/Label); no extra WebUI
  change is required. Optionally they can be tagged/displayed with their
  `live-measure-miss` source in a future UI improvement.
