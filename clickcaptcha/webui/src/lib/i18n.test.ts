import test from "node:test";
import assert from "node:assert/strict";

import { en } from "./locales/en.ts";
import { zhCN } from "./locales/zh-CN.ts";
import { locale, localizeError, setLocale, translate } from "./i18n.ts";

test("en and zh-CN dictionaries have identical keys and placeholders", () => {
  const enKeys = Object.keys(en).sort();
  const zhKeys = Object.keys(zhCN).sort();
  assert.deepEqual(zhKeys, enKeys);
  for (const key of enKeys) {
    const enValue = en[key as keyof typeof en];
    const zhValue = zhCN[key as keyof typeof en];
    assert.ok(enValue.trim().length > 0, `empty English message: ${key}`);
    assert.ok(zhValue.trim().length > 0, `empty Chinese message: ${key}`);
    const placeholders = (value: string) =>
      [...value.matchAll(/\{(\w+)\}/g)].map((match) => match[1]).sort();
    assert.deepEqual(
      placeholders(zhValue),
      placeholders(enValue),
      `placeholder mismatch for ${key}`,
    );
  }
});

test("translate interpolates parameters", () => {
  assert.equal(translate("en", "header.queue", { count: 4 }), "queue 4");
  assert.equal(translate("zh-CN", "header.queue", { count: 4 }), "队列 4");
  assert.equal(
    translate("zh-CN", "label.queue", { count: 9 }),
    "队列（9）",
  );
});

test("localizeError translates known API codes and strips duplicate prefix", () => {
  setLocale("zh-CN", false);
  const message = localizeError(
    "captcha_rejected",
    "gateway rejected the captcha: 验证码输入错误",
  );
  assert.equal(message, "网关拒绝验证码：验证码输入错误");
  setLocale("en", false);
  assert.equal(
    localizeError("captcha_rejected", "gateway rejected the captcha: bad"),
    "Gateway rejected the captcha: bad",
  );
  assert.equal(localizeError("unknown_code", "raw fallback"), "raw fallback");
  locale.set("en");
});
