<script>
  import { api } from "../lib/api.js";
  import VerifySection from "./VerifySection.svelte";

  export let provider = "";
  export let verifyChecked = false;
  export let onVerifyChange = () => {};
  export let onChanged = async () => {};

  let items = [];
  let loading = false;
  let error = "";
  let message = "";
  let lastProvider = null;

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

  async function load() {
    loading = true;
    error = "";
    try {
      const data = await api("/api/queue");
      items = data.items || [];
      if (data.error) error = data.error;
    } catch (err) {
      error = String(err.message || err);
    } finally {
      loading = false;
    }
  }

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
  <div class="queue-grid">
    {#each items as item (item.name)}
      <article class="queue-card">
        <div class="queue-card-head">
          <span class="tag">{item.name}</span>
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
        <VerifySection
          name={item.name}
          suggestion={item.suggestion}
          verifiable={item.verifiable}
          verifyExpired={item.verify_expired}
          verifyTtlSeconds={item.verify_ttl_seconds}
          {verifyChecked}
          {onVerifyChange}
          compact={true}
          globalKeys={false}
          onSave={(code, verify, used) =>
            saveItem(item.name, code, verify, used)}
          onSkip={() => skipItem(item.name)}
        />
      </article>
    {/each}
  </div>
{/if}
