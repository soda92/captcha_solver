<script>
  import { onDestroy, onMount } from "svelte";

  import { api } from "../lib/api.js";
  import QueueRow from "./QueueRow.svelte";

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
  let filter = "all";
  const REFRESH_MS = 2000;

  function statusRank(item) {
    if (item.verify_expired) return 2;
    if (item.verifiable) return 0;
    return 1;
  }

  $: orderedItems = [...items].sort((a, b) => {
    const rank = statusRank(a) - statusRank(b);
    if (rank !== 0) return rank;
    if (a.verifiable && b.verifiable && !a.verify_expired && !b.verify_expired) {
      const remA = a.verify_remaining_seconds ?? 9999;
      const remB = b.verify_remaining_seconds ?? 9999;
      if (remA !== remB) return remA - remB;
    }
    return String(a.name).localeCompare(String(b.name));
  });

  $: shownItems = orderedItems.filter((item) => {
    if (filter === "ready") return item.verifiable && !item.verify_expired;
    if (filter === "expired") return item.verify_expired;
    return true;
  });

  $: if (provider !== lastProvider) {
    lastProvider = provider;
    if (provider) void load();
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
      if (document.visibilityState !== "visible") return;
      const active = document.activeElement;
      if (
        active &&
        active.closest?.(".queue-list") &&
        ["INPUT", "TEXTAREA", "SELECT"].includes(active.tagName)
      ) {
        return;
      }
      void load(true);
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
  <label class="hint">
    show
    <select
      id="queue-filter"
      name="queue-filter"
      value={filter}
      on:change={(event) => (filter = event.target.value)}
    >
      <option value="all">all ({items.length})</option>
      <option value="ready">verify ready</option>
      <option value="expired">expired</option>
    </select>
  </label>
  <span class="status">
    {shownItems.length} of {items.length} queued · ready first
  </span>
</div>
{#if error}
  <p class="msg">{error}</p>
{/if}
{#if message}
  <p class="msg ok-msg">{message}</p>
{/if}
{#if !loading && !items.length}
  <p class="empty">Queue is empty. New images will be fetched automatically.</p>
{:else if !loading && !shownItems.length}
  <p class="empty">No queued images match this filter.</p>
{:else}
  <div class="queue-list">
    {#each shownItems as item, index (item.name)}
      <QueueRow
        {item}
        {index}
        {provider}
        {verifyChecked}
        {onVerifyChange}
        onSave={(code, verify, used) =>
          saveItem(item.name, code, verify, used)}
        onSkip={() => skipItem(item.name)}
      />
    {/each}
  </div>
{/if}
