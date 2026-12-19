import test from "node:test";
import assert from "node:assert/strict";

import {
  boxContainsPoint,
  boxLabel,
  boxesAtPoint,
  clampBox,
  nextPromptOrder,
  nextTargetOrder,
  pickOverlapBox,
} from "./boxInteraction.js";

const natural = { w: 100, h: 80 };
const boxes = [
  { id: 1, role: "glyph", box: [10, 10, 60, 60] },
  { id: 2, role: "glyph", target_order: 1, box: [30, 10, 90, 60] },
  { id: 3, role: "glyph", box: [200, 200, 220, 220] },
];

test("boxContainsPoint and boxesAtPoint find overlaps", () => {
  assert.equal(boxContainsPoint([0, 0, 10, 10], { x: 5, y: 5 }), true);
  assert.equal(boxContainsPoint([0, 0, 10, 10], { x: 11, y: 5 }), false);
  assert.deepEqual(
    boxesAtPoint({ x: 45, y: 30 }, boxes).map((item) => item.id),
    [1, 2],
  );
});

test("pickOverlapBox cycles top to underneath on repeated clicks", () => {
  const point = { x: 45, y: 30 };
  const top = pickOverlapBox(point, boxes[1], boxes, null);
  assert.equal(top.id, 2);
  const under = pickOverlapBox(point, boxes[1], boxes, top.id);
  assert.equal(under.id, 1);
  const back = pickOverlapBox(point, boxes[1], boxes, under.id);
  assert.equal(back.id, 2);
  // A click away from any overlap keeps the clicked box.
  const clear = pickOverlapBox({ x: 5, y: 5 }, boxes[0], boxes, null);
  assert.equal(clear.id, 1);
});

test("clampBox keeps boxes inside the image and non-degenerate", () => {
  assert.deepEqual(clampBox([-5, 10, 20, 999], natural), [0, 10, 20, 79]);
  assert.deepEqual(clampBox([50, 50, 50, 50], natural), [50, 50, 51, 51]);
});

test("boxLabel and order cycling", () => {
  assert.equal(boxLabel({ role: "prompt", order: 2 }), "P2");
  assert.equal(boxLabel({ role: "glyph", target_order: 3 }), "T3");
  assert.equal(boxLabel({ role: "glyph" }), "G");
  assert.equal(nextTargetOrder(1, 3), 2);
  assert.equal(nextTargetOrder(3, 3), null);
  assert.equal(nextTargetOrder(undefined, 3), 1);
  assert.equal(nextPromptOrder(3, 3), 1);
  assert.equal(nextPromptOrder(1, 3), 2);
});
