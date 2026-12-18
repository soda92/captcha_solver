<script>
  export let suggestion = null;
  export let verifiable = false;
  export let onUse = () => {};
  export let onVerifySave = () => {};

  $: text = suggestion && suggestion.text ? suggestion.text : "";
  $: level =
    !text ||
    suggestion.confidence === null ||
    suggestion.confidence === undefined
      ? ""
      : suggestion.confidence >= -0.45
        ? "high"
        : suggestion.confidence >= -0.7
          ? "medium"
          : "low";
  $: canVerifySave = Boolean(verifiable && text && level === "high");
</script>

<div class="queue-prediction prediction-box" title="Model prediction">
  <span class="prediction-label">
    model prediction{#if text && level} · {level} confidence{/if}
  </span>
  <div class="prediction-content">
    <strong class="code-font">{text || "—"}</strong>
    {#if text}
      <div class="prediction-actions">
        <button class="secondary" on:click={onUse}>Use</button>
        {#if canVerifySave}
          <button
            class="primary"
            on:click={onVerifySave}
            title="One throwaway login attempt; saves only if the gateway accepts (Ctrl+Enter)"
          >
            Verify &amp; save (Ctrl+Enter)
          </button>
        {/if}
      </div>
    {/if}
  </div>
</div>
