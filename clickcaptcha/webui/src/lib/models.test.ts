import test from "node:test";
import assert from "node:assert/strict";

import {
  normalizeBox,
  normalizeProposalTarget,
  pointConfidenceLevel,
  serializeBox,
  serializeBoxes,
  suggestionFromDetect,
  summarizeClickGallery,
} from "./models.ts";

test("normalizeBox separates UI origin from persisted source", () => {
  const manual = normalizeBox({
    id: 4,
    role: "glyph",
    box: [10, 20, 30, 40],
    source: "manual",
    origin: "local",
    reviewed: true,
    char: "甲",
  });
  assert.ok(manual);
  assert.deepEqual(manual, {
    id: 4,
    role: "glyph",
    box: [10, 20, 30, 40],
    source: "manual",
    origin: "local",
    reviewed: true,
    char: "甲",
  });
  const proposal = normalizeBox(
    { role: "glyph", target_order: "2", angle: 3.5, box: [1, 2, 3, 4] },
    { origin: "proposal" },
  );
  assert.ok(proposal);
  assert.equal(proposal.origin, "proposal");
  assert.equal(proposal.target_order, 2);
  assert.equal(proposal.angle, 3.5);
});

test("serializeBox strips UI-only id/origin and keeps backend schema", () => {
  const prompt = normalizeBox({
    id: 1,
    role: "prompt",
    order: 1,
    box: [0, 0, 10, 10],
  });
  const target = normalizeBox(
    {
      id: 2,
      role: "glyph",
      target_order: 1,
      angle: -5,
      box: [20, 20, 40, 40],
      source: "manual",
    },
    { origin: "proposal" },
  );
  assert.ok(prompt && target);
  const boxes = [prompt, target];
  assert.deepEqual(serializeBoxes(boxes), [
    { role: "prompt", box: [0, 0, 10, 10], source: "caption", order: 1 },
    {
      role: "glyph",
      box: [20, 20, 40, 40],
      source: "manual",
      target_order: 1,
      angle: -5,
    },
  ]);
  assert.equal("id" in serializeBox(prompt), false);
  assert.equal("origin" in serializeBox(target), false);
});

test("normalizeBox and normalizeProposalTarget reject malformed boxes", () => {
  assert.equal(normalizeBox({ role: "glyph", box: [1, 2, 3] }), null);
  assert.equal(normalizeBox(null), null);
  assert.equal(normalizeProposalTarget({ order: 1, box: "bad" }), null);
  assert.deepEqual(normalizeProposalTarget({ order: "2", box: [1, 2, 3, 4] }), {
    order: 2,
    box: [1, 2, 3, 4],
  });
});

test("suggestionFromDetect sorts target boxes and keeps 3 points", () => {
  const suggestion = suggestionFromDetect(
    {
      points: [[10, 20], [30, 40], [50, 60]],
      confidence: 0.51,
      detector_model: "atrust_yolo_smoke2.pt",
      proposal: {
        target_boxes: [
          { order: 3, box: [40, 40, 60, 60] },
          { order: 1, box: [0, 10, 20, 30] },
          { order: 2, box: [20, 30, 40, 50] },
        ],
      },
    },
    "fallback.pt",
  );
  assert.ok(suggestion);
  assert.equal(suggestion.model, "atrust_yolo_smoke2.pt");
  assert.deepEqual(suggestion.boxes, [
    [0, 10, 20, 30],
    [20, 30, 40, 50],
    [40, 40, 60, 60],
  ]);
  assert.deepEqual(suggestion.points, [[10, 20], [30, 40], [50, 60]]);
  assert.equal(
    suggestionFromDetect({
      points: [],
      confidence: 0,
      proposal: { target_boxes: [] },
    }),
    null,
  );
});

test("pointConfidenceLevel prioritizes conflicts and margins", () => {
  assert.equal(pointConfidenceLevel(0.9, 0.2, false), "high");
  assert.equal(pointConfidenceLevel(0.9, 0.06, false), "medium");
  assert.equal(pointConfidenceLevel(0.9, 0.02, false), "low");
  assert.equal(pointConfidenceLevel(0.9, 0.2, true), "low");
  assert.equal(pointConfidenceLevel(0.68, null, false), "high");
  assert.equal(pointConfidenceLevel(0.5, null, false), "medium");
});

test("summarizeClickGallery counts accepted, edited and manual", () => {
  const stats = summarizeClickGallery([
    { kind: "click", suggestion_outcome: "accepted" },
    { kind: "click", suggestion_outcome: "accepted" },
    { kind: "click", suggestion_outcome: "edited" },
    { kind: "click" },
    { kind: "text", suggestion_outcome: "accepted" },
  ]);
  assert.deepEqual(stats, {
    accepted: 2,
    edited: 1,
    assisted: 3,
    manual: 1,
    rate: 2 / 3,
  });
  assert.equal(summarizeClickGallery([]).rate, null);
});
