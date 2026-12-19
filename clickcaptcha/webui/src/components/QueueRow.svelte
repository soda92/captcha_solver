<script>
  import { t as i18nT } from "../lib/i18n.ts";
  import PredictionBox from "./PredictionBox.svelte";
  import VerifySection from "./VerifySection.svelte";

  export let item = null;
  export let index = 0;
  export let provider = "";
  export let verifyChecked = false;
  export let onVerifyChange = () => {};
  export let onSave = () => {};
  export let onSkip = () => {};

  let verifyRef = null;
  $: tr = $i18nT;

  function formatAge(seconds) {
    if (seconds === null || seconds === undefined) return "";
    if (seconds < 60) return `${seconds}s`;
    return `${Math.floor(seconds / 60)}m`;
  }

  $: imageSrc =
    "/api/inbox/image?name=" +
    encodeURIComponent(item.name) +
    "&provider=" +
    encodeURIComponent(provider);
</script>

<article class="queue-row" class:active={index === 0}>
  <div class="queue-row-main">
    <div class="queue-row-head">
      <span class="tag">{item.name}</span>
      {#if index === 0}
        <span class="tag active-tag">{tr("queue.active")}</span>
      {/if}
      {#if item.verify_expired}
        <span class="tag warn-tag">
          {tr("queue.verifyExpired")}{#if item.age_seconds !== null && item.age_seconds !== undefined}
            · {tr("queue.ago", { age: formatAge(item.age_seconds) })}{/if}
        </span>
      {:else if item.verifiable}
        <span class="tag ok-tag">
          {tr("queue.verifyReady")}{#if item.verify_remaining_seconds}
            · {tr("queue.secondsLeft", { seconds: item.verify_remaining_seconds })}{/if}
        </span>
      {:else}
        <span class="tag">{tr("queue.noVerify")}</span>
      {/if}
    </div>
    <div class="queue-image">
      <img src={imageSrc} alt={tr("queue.captchaAlt", { name: item.name })} draggable="false" loading="lazy" />
    </div>
    <PredictionBox
      suggestion={item.suggestion}
      verifiable={item.verifiable}
      onUse={() => void verifyRef?.useSuggestion()}
      onVerifySave={() => void verifyRef?.acceptSuggestion()}
    />
  </div>
  <div class="queue-row-side">
    <VerifySection
      bind:this={verifyRef}
      name={item.name}
      suggestion={item.suggestion}
      verifiable={item.verifiable}
      verifyExpired={item.verify_expired}
      verifyTtlSeconds={item.verify_ttl_seconds}
      {verifyChecked}
      {onVerifyChange}
      compact={index !== 0}
      autoFocus={index === 0}
      globalKeys={index === 0}
      {onSave}
      {onSkip}
    />
  </div>
</article>
