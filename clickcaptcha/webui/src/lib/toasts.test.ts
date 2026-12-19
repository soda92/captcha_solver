import test from "node:test";
import assert from "node:assert/strict";
import { get } from "svelte/store";

import { dismissToast, pushToast, toasts } from "./toasts.ts";

test("pushToast adds and dismissToast removes items", () => {
  toasts.set([]);
  const id = pushToast("Saved", "ok", 0);
  assert.ok(id !== null);
  assert.equal(get(toasts).length, 1);
  assert.equal(get(toasts)[0].message, "Saved");
  assert.equal(get(toasts)[0].kind, "ok");
  dismissToast(id);
  assert.equal(get(toasts).length, 0);
  assert.equal(pushToast("   "), null);
});
