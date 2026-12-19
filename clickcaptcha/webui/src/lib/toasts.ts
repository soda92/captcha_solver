import { writable } from "svelte/store";

export type ToastKind = "info" | "ok" | "error";

export interface ToastItem {
  id: number;
  kind: ToastKind;
  message: string;
}

export const toasts = writable<ToastItem[]>([]);
let nextId = 0;
const timers = new Map<number, ReturnType<typeof setTimeout>>();

export function pushToast(
  message: string,
  kind: ToastKind = "info",
  duration = 3500,
): number | null {
  const text = String(message || "").trim();
  if (!text) return null;
  const id = ++nextId;
  toasts.update((items) => [...items.slice(-4), { id, kind, message: text }]);
  if (duration > 0) {
    timers.set(
      id,
      setTimeout(() => dismissToast(id), duration),
    );
  }
  return id;
}

export function dismissToast(id: number): void {
  const timer = timers.get(id);
  if (timer) {
    clearTimeout(timer);
    timers.delete(id);
  }
  toasts.update((items) => items.filter((item) => item.id !== id));
}
