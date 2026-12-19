// 本地偏好读写的统一入口，避免各组件重复处理 localStorage 异常与键名。

export const STORAGE_KEYS = {
  bgFilter: "captcha.bgfilter.v2",
  magnifier: "captcha.magnifier",
  verify: "captcha.verify",
  textView: "captcha.labeler.textview",
  theme: "captcha.labeler.theme",
  tab: "captcha.labeler.tab",
  provider: "captcha.labeler.provider",
  reviewFilter: "captcha.review.filter",
  galleryFilter: "captcha.gallery.filter",
  gallerySize: "captcha.gallery.size",
} as const;

export function readStorage(key: string): string | null {
  try {
    return localStorage.getItem(key);
  } catch (_) {
    return null;
  }
}

export function writeStorage(key: string, value: string): void {
  try {
    localStorage.setItem(key, value);
  } catch (_) {
    /* 存储不可用 */
  }
}

export function storedBgFilter(): boolean {
  return readStorage(STORAGE_KEYS.bgFilter) !== "0";
}

export function storeBgFilter(value: boolean): void {
  writeStorage(STORAGE_KEYS.bgFilter, value ? "1" : "0");
}

export function storedBoolean(key: string, fallback = false): boolean {
  const raw = readStorage(key);
  if (raw === null) return fallback;
  return raw !== "0";
}

export function storeBoolean(key: string, value: boolean): void {
  writeStorage(key, value ? "1" : "0");
}
