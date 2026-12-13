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
  let verifyChecked = storedVerify();
  let currentName = "";
  let usedSuggestion = false;
  const MAG = 3;
  const LENS = 150;
  let magnifier = storedMagnifier();
  let lens = { visible: false, left: 0, top: 0, bgX: 0, bgY: 0, w: 0, h: 0 };

  function storedVerify() {
    try {
      return localStorage.getItem("captcha.verify") === "1";
    } catch (_) {
      return false;
    }
  }

  function toggleVerify(event) {
    verifyChecked = event.target.checked;
    try {
      localStorage.setItem("captcha.verify", verifyChecked ? "1" : "0");
    } catch (_) {
      /* storage unavailable */
    }
  }

  function storedMagnifier() {
    try {
      return localStorage.getItem("captcha.magnifier") !== "0";
    } catch (_) {
      return true;
    }
  }

  function toggleMagnifier(event) {
    magnifier = event.target.checked;
    try {
      localStorage.setItem("captcha.magnifier", magnifier ? "1" : "0");
    } catch (_) {
      /* storage unavailable */
    }
  }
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

  function naturalPoint(event) {
    if (!imgEl || !natural.w || !natural.h) return null;
    const rect = imgEl.getBoundingClientRect();
    if (!rect.width || !rect.height) return null;
    const localX = event.clientX - rect.left;
    const localY = event.clientY - rect.top;
    return {
      x: Math.max(0, Math.min(natural.w - 1,
        Math.round((localX * natural.w) / rect.width))),
      y: Math.max(0, Math.min(natural.h - 1,
        Math.round((localY * natural.h) / rect.height))),
      localX,
      localY,
    };
  }

  function handleClick(event) {
    if (mode !== "click") return;
    const point = naturalPoint(event);
    if (point) onAddPoint([point.x, point.y]);
  }

  function handleMove(event) {
    if (mode !== "click" || !magnifier) return;
    const point = naturalPoint(event);
    if (!point) return;
    const rect = imgEl.getBoundingClientRect();
    let left = point.localX - LENS / 2;
    let top = point.localY - LENS - 18;
    if (top < 0) top = point.localY + 18;
    left = Math.max(2, Math.min(left, rect.width - LENS - 2));
    top = Math.max(2, Math.min(top, rect.height - LENS - 2));
    lens = {
      visible: true,
      left,
      top,
      bgX: -(point.x * MAG - LENS / 2),
      bgY: -(point.y * MAG - LENS / 2),
      w: natural.w * MAG,
      h: natural.h * MAG,
    };
  }

  function handleLeave() {
    lens = { ...lens, visible: false };
  }

  async function acceptSuggestion() {
    if (!suggestion) return;
    const saved = await onTextSave(suggestion.text, true, true);
    if (saved !== false) textCode = "";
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
         style={`width:${Math.min(natural.w * 2, 860)}px`}
         on:mousemove={handleMove} on:mouseleave={handleLeave} />
    {#each points as point, index}
      <span class="marker"
            style={`left:${(point[0] / natural.w) * 100}%;top:${(point[1] / natural.h) * 100}%`}>
        {index + 1}
      </span>
    {/each}
    {#if lens.visible}
      <span
        class="magnifier"
        aria-hidden="true"
        style={`left:${lens.left}px;top:${lens.top}px;background-image:url('${current.image}');background-size:${lens.w}px ${lens.h}px;background-position:${lens.bgX}px ${lens.bgY}px;`}
      ></span>
    {/if}
  </div>
  {#if mode !== "click" && suggestion}
    <p class="hint">
      Model suggestion: <strong class="code-font">{suggestion.text}</strong>
      {#if suggestionLevel}· {suggestionLevel} confidence{/if}
      <button class="secondary" on:click={useSuggestion}>Use</button>
      {#if canVerify && suggestionLevel === "high"}
        <button
          class="primary"
          on:click={acceptSuggestion}
          title="One throwaway login attempt; saves only if the gateway accepts"
        >
          Verify &amp; save
        </button>
      {/if}
    </p>
  {/if}
  {#if mode === "click"}
    <div class="toolbar">
      <button class="secondary" on:click={onUndo} disabled={!points.length}>Undo</button>
      <button class="secondary" on:click={onClear} disabled={!points.length}>Clear</button>
      <button class="primary" on:click={onSave} disabled={!points.length}>Save</button>
      <button class="secondary" on:click={onSkip}>Skip</button>
      <label class="hint">
        <input
          id="magnifier"
          name="magnifier"
          type="checkbox"
          checked={magnifier}
          on:change={toggleMagnifier}
        />
        Magnifier
      </label>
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
          <input
            id="verify-gateway"
            name="verify"
            type="checkbox"
            checked={verifyChecked}
            on:change={toggleVerify}
          />
          Verify with gateway
        </label>
      {/if}
    </div>
    <p class="hint code-legend">
      <span class="code-font">0</span> zero ·
      <span class="code-font">O</span> letter O ·
      <span class="code-font">1</span> one ·
      <span class="code-font">I</span> cap I ·
      <span class="code-font">l</span> lower L
    </p>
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
