<script>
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
        <span class="tag active-tag">active · shortcuts</span>
      {/if}
      {#if item.verify_expired}
        <span class="tag warn-tag">verify expired</span>
      {:else if item.verifiable}
        <span class="tag ok-tag">verify ready</span>
      {:else}
        <span class="tag">no verify</span>
      {/if}
    </div>
    <div class="queue-image">
      <img src={imageSrc} alt={`captcha ${item.name}`} draggable="false" loading="lazy" />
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
