import { derived, get, writable } from "svelte/store";

import { en, type MessageKey } from "./locales/en.ts";
import { zhCN } from "./locales/zh-CN.ts";

export type Locale = "en" | "zh-CN";
export const SUPPORTED_LOCALES: Locale[] = ["en", "zh-CN"];
const STORAGE_KEY = "captcha.labeler.locale";
export type MessageParams = Record<string, string | number>;

const dictionaries: Record<Locale, Record<MessageKey, string>> = {
  en,
  "zh-CN": zhCN,
};

function normalizeTag(value: string | null | undefined): Locale | null {
  const tag = String(value || "").trim().toLowerCase();
  if (tag === "zh" || tag.startsWith("zh-") || tag.startsWith("zh_")) {
    return "zh-CN";
  }
  if (tag === "en" || tag.startsWith("en-") || tag.startsWith("en_")) {
    return "en";
  }
  return null;
}

function detectLocale(): Locale {
  if (typeof window === "undefined") return "en";
  const urlLang = normalizeTag(
    new URLSearchParams(window.location.search).get("lang"),
  );
  if (urlLang) return urlLang;
  try {
    const stored = normalizeTag(localStorage.getItem(STORAGE_KEY));
    if (stored) return stored;
  } catch (_) {
    /* storage unavailable */
  }
  const candidates = navigator.languages?.length
    ? navigator.languages
    : [navigator.language];
  for (const candidate of candidates) {
    const normalized = normalizeTag(candidate);
    if (normalized) return normalized;
  }
  return "en";
}

export function translate(
  target: Locale,
  key: MessageKey,
  params?: MessageParams,
): string {
  const template =
    dictionaries[target]?.[key] ?? dictionaries.en[key] ?? key;
  if (!params) return template;
  return template.replace(/\{(\w+)\}/g, (match, name) =>
    params[name] !== undefined ? String(params[name]) : match,
  );
}

export const locale = writable<Locale>(detectLocale());

export const t = derived(locale, (current) => {
  return (key: MessageKey, params?: MessageParams) =>
    translate(current, key, params);
});

export function setLocale(next: Locale, persist = true): void {
  const target: Locale = SUPPORTED_LOCALES.includes(next) ? next : "en";
  locale.set(target);
  if (persist) {
    try {
      localStorage.setItem(STORAGE_KEY, target);
    } catch (_) {
      /* storage unavailable */
    }
  }
  if (typeof document !== "undefined") {
    document.documentElement.lang = target;
    document.title = translate(target, "app.title");
  }
}

export function initI18n(): Locale {
  const current = get(locale);
  setLocale(current, false);
  return current;
}

export function localizeError(
  code: string | null | undefined,
  fallback: string | null | undefined,
): string {
  const current = get(locale);
  if (code) {
    const key = `errors.${code}` as MessageKey;
    if (key in dictionaries[current]) {
      let message = fallback || "";
      const prefix = "gateway rejected the captcha: ";
      if (code === "captcha_rejected" && message.startsWith(prefix)) {
        message = message.slice(prefix.length);
      }
      return translate(current, key, { message });
    }
  }
  return fallback || translate(current, "errors.generic");
}
