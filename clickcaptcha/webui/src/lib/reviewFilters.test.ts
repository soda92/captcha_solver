import test from "node:test";
import assert from "node:assert/strict";

import {
  filterReviewEntries,
  hasUnreviewedWork,
  reviewFilterCounts,
} from "./reviewFilters.ts";
import type { LabeledEntry } from "./types.ts";

const entries: LabeledEntry[] = [
  { kind: "click", verified: false, boxes: [], points: [[1, 2]] },
  {
    kind: "click",
    verified: true,
    boxes: [
      { role: "prompt", order: 1, box: [0, 0, 1, 1], source: "caption", reviewed: true },
      { role: "glyph", target_order: 1, box: [1, 1, 2, 2], source: "yolo", reviewed: true },
    ],
    points: [[1, 2]],
  },
  { kind: "text", verified: true, boxes: [], points: [] },
];

test("filterReviewEntries handles all and verified states", () => {
  assert.equal(filterReviewEntries(entries, "all").length, 3);
  assert.equal(filterReviewEntries(entries, "verified").length, 2);
  assert.equal(filterReviewEntries(entries, "unverified").length, 1);
});

test("filterReviewEntries handles missing and unreviewed boxes", () => {
  assert.equal(filterReviewEntries(entries, "missing-boxes").length, 2);
  assert.equal(filterReviewEntries(entries, "unreviewed-boxes").length, 0);
  assert.equal(reviewFilterCounts(entries).all, 3);
});

test("hasUnreviewedWork detects missing or unreviewed boxes", () => {
  assert.equal(hasUnreviewedWork(entries[0]), true);
  assert.equal(hasUnreviewedWork(entries[1]), false);
});
