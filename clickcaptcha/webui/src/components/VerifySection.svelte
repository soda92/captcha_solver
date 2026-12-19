<script>
  import { tick } from "svelte";

  import { t as i18nT } from "../lib/i18n.ts";

  export let name = "";
  export let suggestion = null;
  export let verifiable = false;
  export let verifyExpired = false;
  export let verifyTtlSeconds = 600;
  export let verifyChecked = false;
  export let autoFocus = false;
  export let compact = false;
  export let globalKeys = false;
  export let onSave = async () => false;
  export let onSkip = () => {};
  export let onVerifyChange = () => {};

  let inputEl = null;
  let textCode = "";
  let usedSuggestion = false;
  let loadedName = null;
  let saving = false;
  let error = "";
  let autoFocusActive = false;
  $: tr = $i18nT;

  $: suggestionText = suggestion && suggestion.text ? suggestion.text : "";
  $: suggestionLevel =
    !suggestionText ||
    suggestion.confidence === null ||
    suggestion.confidence === undefined
      ? ""
      : suggestion.confidence >= -0.45
        ? "high"
        : suggestion.confidence >= -0.7
          ? "medium"
          : "low";
  $: canAcceptSuggestion = Boolean(
    verifiable && suggestionText && suggestionLevel === "high",
  );

  function draftKey(itemName) {
    return `captcha.draft.text.${itemName}`;
  }

  function loadTextDraft(itemName) {
    if (!itemName) return "";
    try {
      return localStorage.getItem(draftKey(itemName)) || "";
    } catch (_) {
      return "";
    }
  }

  function persistTextDraft() {
    if (!name || name !== loadedName) return;
    try {
      if (textCode) {
        localStorage.setItem(draftKey(name), textCode);
      } else {
        localStorage.removeItem(draftKey(name));
      }
    } catch (_) {
      /* storage unavailable */
    }
  }

  $: if (name && name !== loadedName) {
    loadedName = name;
    textCode = loadTextDraft(name);
    usedSuggestion = false;
    error = "";
    saving = false;
  }

  $: if (autoFocus && !autoFocusActive && name) {
    autoFocusActive = true;
    tick().then(() => inputEl?.focus());
  }
  $: if (!autoFocus) autoFocusActive = false;

  $: if (name === loadedName) {
    textCode;
    persistTextDraft();
  }

  async function saveCode(rawCode, verify, assisted) {
    const code = String(rawCode || "").trim();
    if (!code || saving) return false;
    saving = true;
    error = "";
    try {
      const result = await onSave(code, verify, assisted);
      if (result === false) return false;
      textCode = "";
      usedSuggestion = false;
      try {
        localStorage.removeItem(draftKey(name));
      } catch (_) {
        /* storage unavailable */
      }
      return true;
    } catch (err) {
      error = String(err?.message || err);
      return false;
    } finally {
      saving = false;
      inputEl?.focus();
    }
  }

  export async function acceptSuggestion() {
    if (!canAcceptSuggestion || saving) return;
    await saveCode(suggestionText, true, true);
  }

  export async function useSuggestion() {
    if (!suggestionText) return;
    usedSuggestion = true;
    textCode = suggestionText;
    await tick();
    inputEl?.focus();
    inputEl?.select();
  }

  function onInputKeydown(event) {
    if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
      event.preventDefault();
      if (canAcceptSuggestion) void acceptSuggestion();
      return;
    }
    if (event.key === "Enter") {
      event.preventDefault();
      void saveCode(textCode, verifiable && verifyChecked, usedSuggestion);
    }
  }

  function handleGlobalKey(event) {
    if (!globalKeys || event.defaultPrevented) return;
    if (["INPUT", "TEXTAREA", "SELECT"].includes(event.target.tagName)) return;
    const mod = event.metaKey || event.ctrlKey;
    if (event.key === "Enter" && mod) {
      event.preventDefault();
      if (canAcceptSuggestion) void acceptSuggestion();
      return;
    }
    if (event.key === "Enter") {
      event.preventDefault();
      void saveCode(textCode, verifiable && verifyChecked, usedSuggestion);
      return;
    }
    if (!mod && !event.altKey && event.key.toLowerCase() === "s") {
      event.preventDefault();
      void onSkip(name);
    }
  }
</script>

<svelte:window on:keydown={handleGlobalKey} />

<div class="verify-section" class:compact={compact}>
  <div class="toolbar">
    <input
      bind:this={inputEl}
      class="captcha-code-input"
      id={`captcha-code-${name}`}
      name="code"
      type="text"
      bind:value={textCode}
      placeholder={tr("verify.placeholder")}
      autocomplete="off"
      on:keydown={onInputKeydown}
    />
    <button
      class="primary"
      on:click={() => saveCode(textCode, verifiable && verifyChecked, usedSuggestion)}
      disabled={saving || !textCode.trim()}
      title={tr("verify.saveEnter")}
    >
      {saving ? tr("common.saving") : tr("verify.saveEnter")}
    </button>
    <button
      class="secondary"
      on:click={() => onSkip(name)}
      disabled={saving}
      title={tr("verify.skipKey")}
    >
      {compact ? tr("verify.skip") : tr("verify.skipKey")}
    </button>
    {#if verifiable}
      <label class="hint">
        <input
          id={`verify-gateway-${name}`}
          name="verify"
          type="checkbox"
          checked={verifyChecked}
          on:change={(event) => onVerifyChange(event.target.checked)}
        />
        {tr("verify.verifyGateway")}
      </label>
    {/if}
  </div>

  {#if !compact}
    <p class="hint">
      {tr("verify.keyboard")}
    </p>
    <p class="hint code-legend">
      {tr("verify.legend")}
    </p>
  {/if}

  {#if verifiable}
    {#if !compact}
      <p class="hint">
        {tr("verify.liveWarning")}
      </p>
    {/if}
  {:else if verifyExpired}
    <p class="hint warn">
      {tr("verify.expired", { minutes: Math.round((verifyTtlSeconds || 600) / 60) })}
    </p>
  {/if}
  {#if error}
    <p class="msg">{error}</p>
  {/if}
</div>
