import test from "node:test";
import assert from "node:assert/strict";

import type { BoxRect } from "./models.ts";

import {
  applyTargetAssignments,
  boxContainsPoint,
  boxLabel,
  boxesAtPoint,
  clampBox,
  demoteTargetBoxes,
  detectPointConflicts,
  nextPromptOrder,
  nextTargetOrder,
  pickOverlapBox,
} from "./boxInteraction.ts";

const natural = { w: 100, h: 80 };
const boxes: Array<{
  id: number;
  role: string;
  target_order?: number;
  box: BoxRect;
}> = [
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

import {
  planTargetAssignments,
  pointBoxCost,
} from "./boxInteraction.ts";

test("planTargetAssignments prefers a manual local box over a proposal target", () => {
  const local = [
    { id: 7, box: [30, 30, 70, 70] as BoxRect },
  ];
  const server = [
    { order: 1, box: [40, 40, 60, 60] as BoxRect, angle: 12, source: "match" },
  ];
  const plan = planTargetAssignments([[50, 50]], local, server);
  assert.equal(plan[0].localId, 7);
  assert.equal(plan[0].serverTarget?.angle, 12);
});

test("planTargetAssignments uses unique local boxes and falls back to server", () => {
  const local = [
    { id: 1, box: [0, 0, 60, 60] as BoxRect },
    { id: 2, box: [40, 0, 100, 60] as BoxRect },
  ];
  const server = [
    { order: 1, box: [10, 10, 30, 30] as BoxRect },
    { order: 2, box: [70, 10, 90, 30] as BoxRect },
  ];
  // Both points are inside both local boxes; assignment should use both uniquely.
  const plan = planTargetAssignments([[25, 30], [55, 30]], local, server);
  assert.deepEqual(plan.map((item) => item.localId), [1, 2]);
  // No local boxes: use proposal targets per order.
  const fallback = planTargetAssignments([[25, 30]], [], server);
  assert.equal(fallback[0].localId, null);
  assert.equal(fallback[0].serverTarget?.order, 1);
});

test("applyTargetAssignments moves target order to the box under the point", () => {
  const boxes = [
    { id: 1, role: "glyph", box: [0, 0, 30, 30] as BoxRect, target_order: 1 },
    { id: 2, role: "glyph", box: [40, 0, 70, 30] as BoxRect, target_order: 2 },
    { id: 3, role: "glyph", box: [80, 0, 110, 30] as BoxRect, target_order: 3 },
    { id: 4, role: "glyph", box: [115, 0, 140, 30] as BoxRect },
  ];
  const result = applyTargetAssignments(boxes, [
    [15, 15],
    [55, 15],
    [130, 15],
  ]);
  const byId = new Map(result.map((item) => [item.id, item]));
  assert.equal(byId.get(1)?.target_order, 1);
  assert.equal(byId.get(2)?.target_order, 2);
  assert.equal(byId.get(3)?.target_order, undefined);
  assert.equal(byId.get(4)?.target_order, 3);
});

test("detectPointConflicts finds occupied, overlapping and close points", () => {
  const boxes: BoxRect[] = [
    [0, 0, 40, 40],
    [30, 0, 70, 40],
    [5, 5, 25, 25],
  ];
  const occupied = detectPointConflicts(
    [
      [10, 10],
      [50, 20],
      [20, 20],
    ],
    boxes,
  );
  assert.ok(
    occupied.some((item) => item.reason === "occupies" && item.points.includes(3)),
  );
  const close = detectPointConflicts(
    [
      [5, 5],
      [12, 5],
      [90, 90],
    ],
    [[0, 0, 10, 10], [15, 0, 25, 10], [80, 80, 100, 100]],
  );
  assert.ok(close.some((item) => item.reason === "close"));
});

test("demoteTargetBoxes keeps geometry as a local distractor box", () => {
  const result = demoteTargetBoxes([
    {
      role: "glyph",
      box: [10, 10, 30, 30] as BoxRect,
      target_order: 2,
      angle: -10,
      origin: "proposal",
    },
    { role: "prompt", order: 1, box: [0, 0, 5, 5] as BoxRect, origin: "local" },
  ]);
  assert.deepEqual(result[0], {
    role: "glyph",
    box: [10, 10, 30, 30],
    origin: "local",
  });
  assert.deepEqual(result[1], {
    role: "prompt",
    order: 1,
    box: [0, 0, 5, 5],
    origin: "local",
  });
});

test("pointBoxCost ranks containing boxes before outside boxes", () => {
  const inside = pointBoxCost([25, 25], [0, 0, 50, 50]);
  const outside = pointBoxCost([55, 25], [0, 0, 50, 50]);
  assert.ok(inside !== null && outside !== null && inside < outside);
  assert.equal(pointBoxCost([100, 100], [0, 0, 10, 10]), null);
});
