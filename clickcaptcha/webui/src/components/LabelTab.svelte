<script>
  import { tick } from "svelte";

  import HistoryPanel from "./HistoryPanel.svelte";

  export let mode = "click";
  export let provider = "";
  export let historyVersion = 0;
  export let current = null;
  export let natural = { w: 0, h: 0 };
  export let points = [];
  export let hint = "";
  export let message = "";
  export let prefetch = 0;
  export let verifyEnabled = false;

  export let onAddPoint = () => {};
  export let onUndo = () => {};
  export let onClear = () => {};
  export let onSave = () => {};
  export let onSkip = () => {};
  export let onTextSave = () => {};

  let imgEl = null;
  let inputEl = null;
  let textCode = "";
  let verifyChecked = false;
  let currentName = "";
  let usedSuggestion = false;
  $: canVerify = verifyEnabled && Boolean(current && current.verifiable);
  $: suggestion =
    current && current.suggestion && current.suggestion.text
      ? current.suggestion
      : null;
  $: suggestionLevel =
    !suggestion || suggestion.confidence === null || suggestion.confidence === undefined
      ? ""
      : suggestion.confidence >= -0.45
        ? "high"
        : suggestion.confidence >= -0.7
          ? "medium"
          : "low";

  function draftKey(name) {
    return `captcha.draft.text.${name}`;
  }

  function loadTextDraft(name) {
    try {
      return localStorage.getItem(draftKey(name)) || "";
    } catch (_) {
      return "";
    }
  }

  function persistTextDraft() {
    if (!current) return;
    try {
      if (textCode) {
        localStorage.setItem(draftKey(current.name), textCode);
      } else {
        localStorage.removeItem(draftKey(current.name));
      }
    } catch (_) {
      /* storage unavailable */
    }
  }

  $: if (current && current.name !== currentName) {
    currentName = current.name;
    usedSuggestion = false;
    textCode = loadTextDraft(current.name);
    if (mode === "text") {
      tick().then(() => inputEl?.focus());
    }
  }

  $: if (current && current.name === currentName) {
    textCode;
    persistTextDraft();
  }

  function handleClick(event) {
    if (!imgEl || mode !== "click" || !natural.w || !natural.h) return;
    const rect = imgEl.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const x = Math.max(0, Math.min(natural.w - 1,
      Math.round(((event.clientX - rect.left) * natural.w) / rect.width)));
    const y = Math.max(0, Math.min(natural.h - 1,
      Math.round(((event.clientY - rect.top) * natural.h) / rect.height)));
    onAddPoint([x, y]);
  }

  async function useSuggestion() {
    if (!suggestion) return;
    usedSuggestion = true;
    textCode = suggestion.text;
    await tick();
    if (inputEl) {
      inputEl.focus();
      inputEl.select();
    }
  }

  async function submitText() {
    if (!textCode.trim()) return;
    const saved = await onTextSave(
      textCode.trim(),
      canVerify && verifyChecked,
      usedSuggestion,
    );
    if (saved !== false) textCode = "";
  }
</script>

<p class="hint">{hint}</p>
{#if !current}
  <p class="empty">
    Waiting for images. Fetching starts automatically when fewer than
    {prefetch} are queued.
  </p>
{:else}
  <div class="stage" on:click={handleClick} role="presentation">
    <img bind:this={imgEl} src={current.image} alt="captcha" draggable="false"
         style={`width:${Math.min(natural.w * 2, 860)}px`} />
    {#each points as point, index}
      <span class="marker"
            style={`left:${(point[0] / natural.w) * 100}%;top:${(point[1] / natural.h) * 100}%`}>
        {index + 1}
      </span>
    {/each}
  </div>
  {#if mode !== "click" && suggestion}
    <p class="hint">
      Model suggestion: <strong>{suggestion.text}</strong>
      {#if suggestionLevel}· {suggestionLevel} confidence{/if}
      <button class="secondary" on:click={useSuggestion}>Use</button>
    </p>
  {/if}
  {#if mode === "click"}
    <div class="toolbar">
      <button class="secondary" on:click={onUndo} disabled={!points.length}>Undo</button>
      <button class="secondary" on:click={onClear} disabled={!points.length}>Clear</button>
      <button class="primary" on:click={onSave} disabled={!points.length}>Save</button>
      <button class="secondary" on:click={onSkip}>Skip</button>
      <span class="status">{points.length} point{points.length === 1 ? "" : "s"}</span>
    </div>
  {:else}
    <div class="toolbar">
      <input
        bind:this={inputEl}
        id="captcha-code"
        name="code"
        type="text"
        bind:value={textCode}
        placeholder="captcha code"
        autocomplete="off"
        on:keydown={(event) => {
          if (event.key === "Enter") {
            event.preventDefault();
            void submitText();
          }
        }}
      />
      <button class="primary" on:click={submitText} disabled={!textCode.trim()}>Save</button>
      <button class="secondary" on:click={onSkip}>Skip</button>
      {#if canVerify}
        <label class="hint">
          <input id="verify-gateway" name="verify" type="checkbox" bind:checked={verifyChecked} />
          Verify with gateway
        </label>
      {/if}
    </div>
    {#if canVerify}
      <p class="hint">
        Live verification submits a throwaway login with the entered code; a
        wrong code counts as a login attempt. Verify only while the image is
        displayed.
      </p>
    {/if}
  {/if}
{/if}
{#if mode !== "click"}
  <HistoryPanel {provider} version={historyVersion} />
{/if}
<p class="msg">{message}</p>
