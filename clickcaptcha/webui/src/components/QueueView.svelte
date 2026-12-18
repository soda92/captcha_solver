<script>
  import { onDestroy, onMount } from "svelte";

  import { api } from "../lib/api.js";
  import VerifySection from "./VerifySection.svelte";

  export let provider = "";
  export let verifyChecked = false;
  export let onVerifyChange = () => {};
  export let onChanged = async () => {};

  let items = [];
  let loading = false;
  let inFlight = false;
  let error = "";
  let message = "";
  let lastProvider = null;
  let refreshTimer = null;
  const REFRESH_MS = 2000;

  $: if (provider !== lastProvider) {
    lastProvider = provider;
    if (provider) void load();
  }

  function imageUrl(name) {
    return (
      "/api/inbox/image?name=" +
      encodeURIComponent(name) +
      "&provider=" +
      encodeURIComponent(provider)
    );
  }

  async function load(silent = false) {
    if (inFlight) return;
    inFlight = true;
    if (!silent) loading = true;
    if (!silent) error = "";
    try {
      const data = await api("/api/queue");
      items = data.items || [];
      if (data.error) error = data.error;
    } catch (err) {
      if (!silent) error = String(err.message || err);
    } finally {
      inFlight = false;
      if (!silent) loading = false;
    }
  }

  onMount(() => {
    refreshTimer = setInterval(() => {
      if (document.visibilityState === "visible") void load(true);
    }, REFRESH_MS);
  });

  onDestroy(() => {
    if (refreshTimer) clearInterval(refreshTimer);
  });

  async function saveItem(name, code, verify, usedSuggestion) {
    try {
      const data = await api("/api/text", {
        name,
        code,
        verify,
        used_suggestion: usedSuggestion,
      });
      message = data.verified
        ? `${name}: verified and saved`
        : `${name}: saved without verification`;
      await onChanged(true);
      await load();
      return true;
    } catch (err) {
      error = String(err.message || err);
      throw err;
    }
  }

  async function skipItem(name) {
    error = "";
    try {
      await api("/api/skip", { name });
      message = `${name}: skipped`;
      await onChanged(false);
      await load();
    } catch (err) {
      error = String(err.message || err);
    }
  }
</script>

<p class="hint">
  Queue view: all pending text CAPTCHA images with the same verify/save controls.
  Fresh images can be gateway-verified; expired ones save without verification.
</p>
<div class="toolbar">
  <button class="secondary" on:click={load} disabled={loading}>
    {loading ? "Loading…" : "Refresh queue"}
  </button>
  <span class="status">{items.length} queued</span>
</div>
{#if error}
  <p class="msg">{error}</p>
{/if}
{#if message}
  <p class="msg ok-msg">{message}</p>
{/if}
{#if !loading && !items.length}
  <p class="empty">Queue is empty. New images will be fetched automatically.</p>
{:else}
  <div class="queue-list">
    {#each items as item, index (item.name)}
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
            <img
              src={imageUrl(item.name)}
              alt={`captcha ${item.name}`}
              draggable="false"
              loading="lazy"
            />
          </div>
          <div class="queue-prediction" title="Model prediction">
            <span class="prediction-label">model prediction</span>
            <strong class="code-font">
              {item.suggestion && item.suggestion.text
                ? item.suggestion.text
                : "—"}
            </strong>
          </div>
        </div>
        <div class="queue-row-side">
          <VerifySection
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
            onSave={(code, verify, used) =>
              saveItem(item.name, code, verify, used)}
            onSkip={() => skipItem(item.name)}
          />
        </div>
      </article>
    {/each}
  </div>
{/if}
