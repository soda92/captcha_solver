# labeler

Flask + Svelte labeler for the vpngui CAPTCHA sample stores. It fetches new
images anonymously, lets you label them (click points or text), verifies text
answers against the gateway, and runs training/evaluation in the browser.

```bash
# one provider
uv run --extra click python -m clickcaptcha.labeler --profile <name> --open

# several providers in one site (recommended)
uv run --extra click python -m clickcaptcha.labeler \
  --account atrust=玉桥VPN-1 --account vone=大红门Vone-AI6 \
  --provider-max atrust=100 --provider-max vone=400 \
  --port 8765 --open
```

`--provider vone` selects text mode automatically; `--provider atrust`
(click) is the default. With `--account PROVIDER=PROFILE` (repeatable) one
process serves every provider, and the header gets a provider selector. APIs
take `?provider=<name>` and fetching/pausing is per provider. Daily fetch caps
are per provider (`--provider-max PROVIDER=N`, overriding `--max-per-day`;
0 = unlimited); the click captcha is harder, so give aTrust a smaller cap. See
`docs/vone-captcha.md` for the VONE profile.

## Modules

| Module | Responsibility |
| :--- | :--- |
| `config.py` | Paths (`~/.config/vpngui/...`), profile lookup, fetch state, inbox index (`fetch_records`/`gateway_index`), image suffix sniffing |
| `store.py` | Sample layout (`<label>_<sha12>.png` + `index.jsonl`), click/text saving, `verified` flag, `update_label`, index rewrite |
| `fetch.py` | `BaseFetcher` pacing (10 s floor, jitter, daily cap, exponential backoff, session reset); `AtrustFetcher` (authConfig/checkCode); `VoneFetcher` (legacy TLS `/vone/login/gid`, `cgid` metadata, `verify_code`) |
| `evaluation.py` | Click point comparison, dataset export/evaluation, calibration, cached VONE text prediction |
| `boxes.py` | Box schema normalization, box proposals, maintenance/repair; re-exports suggestion/export helpers |
| `box_suggestions.py` | AI suggestion outcome scoring (`accepted`/`edited`) and saved-entry re-evaluation |
| `box_export.py` | YOLO scene/label export plus prompt/target crop metadata |
| `services/stats.py` | Queue/label counts and per-point model accuracy aggregation |
| `services/audit.py` | Structured `labeler_audit` JSON logging helpers |
| `routes/{models,train,review,system}.py` | Flask blueprints grouped by API domain |
| `web.py` | Thin Flask composition root: provider contexts, fetch queue, click labeling/history routes |
| `cli.py` | Argument parsing, provider/mode defaults, server start |

The Svelte UI lives in `../webui` and talks only to `web.py`'s JSON endpoints.

## APIs

| Endpoint | Purpose |
| :--- | :--- |
| `GET /api/state` | mode, provider, verify support, paused, cooldown |
| `GET /api/stats` | queue, labeled counts, daily fetch count, calibration, paused/cooldown |
| `POST /api/fetch` | `{"paused": bool}` pause/resume automatic fetching |
| `GET /api/next` | next inbox image (fetches when the queue is low), or a cooldown/error/paused response |
| `POST /api/save` | save click points |
| `POST /api/text` | save a text code; `{"verify": true}` checks it against the gateway first |
| `POST /api/skip` | move the image to `inbox/skipped/` |
| `GET /api/labeled/list` | labeled entries (without `_file`) |
| `GET /api/labeled/image?sha=` | sample image |
| `POST /api/labeled/predict` | solver/model prediction for one entry (click or text) |
| `POST /api/labeled/correct` | replace an unverified text label (renames the image) |
| `POST /api/labeled/relabel` | move a sample back to the inbox |
| `POST /api/labeled/delete` | delete a sample |
| `POST /api/eval`, `POST /api/calibrate` | click evaluation / threshold calibration |
| `POST /api/train` | start a background training job (synthetic/finetune/detector/vone/compare_vone) |
| `POST /api/train/stop` | terminate the running training job |
| `GET /api/train/status` | job running flag, elapsed seconds, config, log |
| `GET /api/train/metrics` | last VONE metrics JSON |

## UI

- **Label**: click points or type the code. `Enter` saves, `S` skips, `Ctrl+Z`
  undoes clicks, `?` shows help. Drafts (code or points) survive a refresh.
  Code text uses a disambiguated monospace (slashed zero, tailed `l`, serifed
  `I`) with a `0/O/1/I/l` legend. Click mode has a 3× hover **magnifier** and
  arrow-key nudging of the last point (Shift = 5 px). In text mode the current image gets a model suggestion
  with a high/medium/low confidence, a **Use** button (fills/selects, never
  auto-saves) and, for high confidence, a one-click **Verify & save** (one
  throwaway login attempt). The **Verify with gateway** checkbox and the
  magnifier toggle persist across refreshes.
- **Review**: confirmed samples, filtered by all/verified/unverified; for text,
  shows the model's reading and offers "Use model answer" for unverified
  labels. Verified labels are locked.
- **Accuracy panel** (text, in the Label tab): live exact / character accuracy
  over the latest N samples, confidence buckets and a collapsible
  prediction-vs-label table. New labels are scored when saved; older labels are
  backfilled on demand (cached per process/model). `assisted` marks labels that
  started from the suggestion and is excluded from the unassisted metric.
  Mismatches can be exported as CSV. Queued images are served even when the
  daily fetch cap is reached or a fetch fails (only an empty queue shows it).
- **Train**: two groups. **VONE text solver** is the only job that trains the
  VONE model (`vone.pth`); **aTrust click solver** has pretrain / fine-tune /
  detector for the click pipeline (`embedder*.pt`, `detector.pt`). “steps” is
  epochs for VONE and steps for the click jobs. The tab includes a
  “Which button should I use?” table, an auto-scrolling log, progress/ETA and
  the last VONE metrics.
- **Evaluate**: click evaluation and calibration.
- **Header**: queue/counts, daily fetch, next-fetch countdown, pause/resume,
  session labels/min, theme (Auto/Dark/Light) and keyboard help.

## Notes

- The labeler only fetches; it never submits credentials except the opt-in
  gateway verification, which uses a throwaway account.
- VONE and PHIS/EasyConnect samples are separate stores and must not be mixed.
- Fetch failures back off and reset the TLS session; repeated
  `RemoteDisconnected` usually means the IP is being throttled, not a lockout.
- Save/edit/detect actions emit structured `labeler_audit {json}` info lines
  (model, suggestion/final points, per-point moves, accepted/edited outcome and
  box counts) to the server log, e.g. `rg labeler_audit /tmp/opencode/labeler.log`.
