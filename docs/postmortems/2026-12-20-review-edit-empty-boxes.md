# Postmortem: Gallery Edit opens an empty Review editor for box-less samples

- **Date:** 2026-12-20
- **Fix commit:** `d3e4ba4` (`fix(review): auto-detect boxes for box-less samples in edit`)
- **Affected area:** Gallery → Review edit entry for aTrust click samples
- **Severity:** UX / workflow blocker for newly imported samples (no data loss)

## Summary

Clicking **Edit** on a Gallery card navigated to the correct Review sample, but
the editor looked like the wrong page: no boxes were drawn, the count showed
`0 prompt · 0/3 target · 0 glyph`, and `PairPreviews` was absent. All 7 samples
under the Gallery's default **unreviewed** filter were affected, so it appeared
as if Gallery → Edit always opened a broken Review page.

## Impact

- 7 newly imported live-store samples had three saved click points but
  `boxes: null` / `boxes_source: null`.
- Review edit opened with zero boxes, so box-dependent controls and
  `PairPreviews` stayed hidden.
- The saved points were still present; pressing **Re-detect boxes (D)** manually
  populated the editor. Nothing was lost or overwritten.

## Root cause

Gallery Edit calls `openReviewSample(sha, true)`, which switches to Review and
passes an edit request to `ReviewTab`. `ReviewTab.startEdit()` only loaded the
boxes already stored on the entry. It did not handle the valid state where an
entry has click points but no stored boxes (for example, older/imported entries
saved without box proposals).

Because the default Gallery filter is **unreviewed**, all seven visible cards
were the box-less samples. The empty editor therefore looked like a different
page rather than an isolated missing-box case.

## Fix

- `ReviewTab.startEdit()` now checks for a click entry with points but no boxes
  and automatically calls the existing `POST /api/labeled/detect-boxes` flow.
- Detection uses the saved points, fills prompt/target/distractor boxes, makes
  `PairPreviews` visible, and remains unsaved until the user presses Save.
- `redetectBoxes()` now captures the target SHA and discards responses if the
  sample changed or editing was cancelled while the request was in flight.

## Verification

- Reproduced from Gallery → Edit on sample `d5dec870d124`.
- After the fix: 9 boxes detected (3 prompt, 3 target, 3 glyph), 3 pair
  previews rendered, and the editor shows the full action dock.
- Frontend tests (24), typecheck and Vite production build passed.

## Lessons / follow-ups

- Treat derived data (boxes, previews) as optional at edit entry and either
  explain its absence or auto-heal from the stored points.
- A default filter that surfaces only edge-case rows can make one bad state look
  like a global UI regression; verify the data shape of the visible rows first.
- Async auto-repair must guard against stale responses after navigation/cancel.
