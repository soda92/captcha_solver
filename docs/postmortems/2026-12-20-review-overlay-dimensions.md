# Postmortem: Review overlay and pair previews misaligned when width/height metadata is missing

- **Date:** 2026-12-20
- **Fix commit:** `29cf73d` (`fix(review): backfill image dimensions for overlay alignment`)
- **Affected area:** Review SVG overlays, point markers, `PairPreviews`, and
  Gallery thumbnails for aTrust click samples
- **Severity:** visual correctness / misleading box locations (no data loss)

## Summary

After auto-detection populated boxes for the box-less samples, prompt boxes
`P1`/`P2`/`P3` appeared below the image over the pair-preview row instead of on
the caption glyphs. Target boxes and point markers were also slightly shifted,
and prompt preview crops were blank.

The sample image is **272×216**, but the UI laid overlays out as if it were
**272×192**: the Y axis was stretched by `216 / 192 = 1.125`, moving caption
boxes at `y=192..206` outside the visible image.

## Impact

- All 7 live-store samples missing `width`/`height` in `index.jsonl` were
  affected.
- Review edit looked like detection was placing boxes at the wrong coordinates,
  even though the proposed box coordinates were correct in image pixels.
- `PairPreviews` used the wrong background scale, producing blank/misaligned
  prompt crops.
- Gallery cards and previews also used the fallback aspect ratio for those rows.

## Root cause

`store.save_sample()` records image dimensions, but older/externally imported
index lines can omit `width` and `height`. `load_index()` returned them as-is.

`ReviewTab` computed:

```js
natural = { w: entry.width || 272, h: entry.height || 192 }
```

and used that value for the SVG `viewBox`, marker positioning, point clamping
and `PairPreviews` crop geometry. It did not use the already-rendered image's
actual `naturalWidth`/`naturalHeight`. Since 216 is a real aTrust image height
(55/285 snapshot samples), the 192 fallback silently corrupted geometry.

## Fix

- `load_index()` now backfills missing `width`/`height` from the resolved image
  file with Pillow, repairing API responses for legacy/imported entries without
  rewriting the index on disk.
- `ReviewTab` tracks the rendered image's `naturalWidth`/`naturalHeight` on
  `load` and prefers it over index metadata for all overlay and preview math.
- Added regression test `test_list_backfills_missing_dimensions_from_image` with
  a 272×216 image and stripped width/height metadata.

## Verification

- Live `GET /api/labeled/list` now returns `272 × 216` for `d5dec870d124`.
- Review DOM: image natural size `272×216`, SVG `viewBox="0 0 272 216"`,
  prompt boxes at `x=132/173/214, y=192` sitting on the caption glyphs.
- `PairPreviews` renders 3 cards with aligned crops.
- Full verification: 101 Python tests, 24 frontend tests, typecheck, build and
  Ruff passed.

## Lessons / follow-ups

- Normalize required image metadata (dimensions) at the storage/API boundary
  rather than duplicating fallbacks in every component.
- Never assume one observed resolution for aspect-sensitive overlay math; use
  the loaded bitmap's intrinsic dimensions as the source of truth.
- Keep a regression test covering non-default image shapes when adding overlay
  or crop features.
