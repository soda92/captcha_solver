import test from "node:test";
import assert from "node:assert/strict";

import type { Point } from "./models.ts";

import {
  activePointIndex,
  clampPoint,
  nudgePoint,
  removePointAt,
} from "./pointEditing.ts";

const natural = { w: 200, h: 100 };

test("clampPoint stays inside image bounds", () => {
  assert.deepEqual(clampPoint([-10, 999], natural), [0, 99]);
  assert.deepEqual(clampPoint([10.4, 20.6], natural), [10, 21]);
});

test("nudgePoint moves only the selected point", () => {
  const points: Point[] = [[10, 10], [50, 50]];
  assert.deepEqual(nudgePoint(points, 1, -5, 600, natural), [
    [10, 10],
    [45, 99],
  ]);
  assert.deepEqual(nudgePoint(points, 9, 1, 1, natural), points);
});

test("removePointAt keeps selection sensible", () => {
  const points: Point[] = [[1, 1], [2, 2], [3, 3]];
  assert.deepEqual(removePointAt(points, 1, 1), {
    points: [[1, 1], [3, 3]],
    selectedPoint: 1,
  });
  assert.deepEqual(removePointAt(points, 2, 1), {
    points: [[1, 1], [2, 2]],
    selectedPoint: 1,
  });
  assert.deepEqual(removePointAt([[1, 1]], 0, 0), {
    points: [],
    selectedPoint: null,
  });
});

test("activePointIndex uses selection or last point", () => {
  assert.equal(activePointIndex([[0, 0], [1, 1]], 0), 0);
  assert.equal(activePointIndex([[0, 0], [1, 1]], 5), 1);
  assert.equal(activePointIndex([[0, 0], [1, 1]], null), 1);
  assert.equal(activePointIndex([], null), -1);
});
