# Bundled CAPTCHA samples

A snapshot of the local vpngui sample stores, committed so a clone can train
and evaluate without collecting anything first. Gateway URLs/IPs and profile
names were removed; there are no credentials, cookies or `cgid` values.

| dir | provider | samples | notes |
| :--- | :--- | :--- | :--- |
| `vone/` | VONE text | 432 | 392 verified against the gateway |
| `atrust/` | aTrust click | 236 | click points + prompt/target/distractor boxes (102 reviewed; duplicates cleaned, auto boxes repaired to 6 glyphs) |

The layout matches `~/.config/vpngui/captcha-samples/<provider>/`:
`<label>_<sha12>.png` plus `index.jsonl`.

## Use in place

```bash
# VONE training
uv run --no-dev python -m clickcaptcha.trainer.train_vone \
  --samples datasets --provider vone

# click labeler / review (no fetch)
uv run --extra click python -m clickcaptcha.labeler \
  --provider atrust --samples datasets --no-fetch
```

Or copy a provider directory into the default store:

```bash
cp -r datasets/vone ~/.config/vpngui/captcha-samples/
```

## Refresh

```bash
PYTHONPATH=. ./.venv/bin/python -m scripts.bundle_samples
```

Reads `~/.config/vpngui/captcha-samples/` and rewrites `datasets/` (strips
gateway/profile/cgid). Commit the result as a new snapshot.

## Provenance

Snapshot: 2026-12-19. The images are gateway-generated CAPTCHA challenges
collected for solver training. Newer VONE rows may include `suggestion` /
`assisted` metadata from the labeler (ignored by training). The aTrust samples
contain vendor-rendered background photos. Treat
this directory as a small periodic snapshot rather than an append-only log:
binary history grows quickly. If it grows past a few tens of MB, move it to
Git LFS or release assets.
