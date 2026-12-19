import test from "node:test";
import assert from "node:assert/strict";

import {
  fallbackImageSize,
  imageNaturalSize,
  naturalPointFromEvent,
} from "./overlay.ts";

test("fallbackImageSize prefers entry metadata", () => {
  assert.deepEqual(fallbackImageSize({ width: 272, height: 216 }), {
    w: 272,
    h: 216,
  });
  assert.deepEqual(fallbackImageSize(null), { w: 272, h: 192 });
});

test("imageNaturalSize returns intrinsic dimensions when loaded", () => {
  assert.deepEqual(
    imageNaturalSize({ naturalWidth: 272, naturalHeight: 216 } as HTMLImageElement),
    { w: 272, h: 216 },
  );
  assert.equal(imageNaturalSize({ naturalWidth: 0, naturalHeight: 0 } as HTMLImageElement), null);
});

test("naturalPointFromEvent maps client coordinates into image pixels", () => {
  const img = {
    getBoundingClientRect: () => ({
      left: 100,
      top: 50,
      width: 544,
      height: 432,
      right: 644,
      bottom: 482,
      x: 100,
      y: 50,
      toJSON: () => ({}),
    }),
  } as HTMLElement;
  const point = naturalPointFromEvent(
    { clientX: 372, clientY: 266 },
    img,
    { w: 272, h: 216 },
  );
  assert.deepEqual(point, { x: 136, y: 108, localX: 272, localY: 216 });
  assert.equal(
    naturalPointFromEvent({ clientX: 372, clientY: 266 }, null, { w: 272, h: 216 }),
    null,
  );
});
