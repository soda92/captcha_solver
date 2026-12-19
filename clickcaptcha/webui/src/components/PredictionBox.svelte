<script>
  import { t as i18nT } from "../lib/i18n.ts";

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
  $: tr = $i18nT;
  $: levelLabel = level
    ? tr("prediction.confidence", { level: tr(`prediction.level.${level}`) })
    : "";
</script>

<div class="queue-prediction prediction-box" title={tr("prediction.title")}>
  <span class="prediction-label">
    {tr("prediction.label")}{#if text && level} · {levelLabel}{/if}
  </span>
  <div class="prediction-content">
    <button
      class="prediction-text code-font"
      type="button"
      disabled={!text}
      on:click={onUse}
      title={text ? tr("prediction.clickUse") : tr("prediction.none")}
    >{text || "—"}</button>
    {#if text}
      <div class="prediction-actions">
        <button class="secondary" on:click={onUse}>{tr("prediction.use")}</button>
        {#if canVerifySave}
          <button
            class="primary"
            on:click={onVerifySave}
            title={tr("prediction.verifySaveTitle")}
          >
            {tr("prediction.verifySave")}
          </button>
        {/if}
      </div>
    {/if}
  </div>
</div>
