<script>
  import { onDestroy } from "svelte";

  import { api } from "../lib/api.js";

  export let provider = "";

  let data = null;
  let loading = false;
  let error = "";
  let timer = null;
  let seq = 0;
  let mismatchesOnly = false;
  let destroyed = false;
  let limit = storedLimit();

  function storedLimit() {
    try {
      const value = Number(localStorage.getItem("captcha.history.limit"));
      if ([25, 50, 100, 200].includes(value)) return value;
    } catch (_) {
      /* storage unavailable */
    }
    return 50;
  }

  function pct(value) {
    if (value === null || value === undefined) return "—";
    return `${Math.round(value * 1000) / 10}%`;
  }

  function bucket(confidence) {
    if (confidence === null || confidence === undefined) return "?";
    if (confidence >= -0.45) return "high";
    if (confidence >= -0.7) return "medium";
    return "low";
  }

  async function load() {
    const current = ++seq;
    const requested = provider;
    loading = true;
    error = "";
    try {
      const result = await api(`/api/history?limit=${limit}`);
      if (destroyed) return;
      if (current === seq && requested === provider) data = result;
    } catch (failure) {
      if (current === seq) error = String(failure.message || failure);
    } finally {
      if (current === seq) {
        loading = false;
        if (timer) clearTimeout(timer);
        if (!destroyed) timer = setTimeout(load, 4000);
      }
    }
  }

  $: if (provider !== undefined && !destroyed) {
    data = null;
    void load();
  }

  $: rows = data
    ? data.entries.filter((row) => !mismatchesOnly || !row.exact)
    : [];
  $: metrics = data ? data.metrics : null;
  $: buckets = metrics ? metrics.buckets : null;

  onDestroy(() => {
    destroyed = true;
    if (timer) clearTimeout(timer);
  });
</script>

<div class="toolbar">
  <label class="hint">
    latest
    <select
      id="history-limit"
      name="history-limit"
      value={limit}
      on:change={(event) => {
        limit = Number(event.target.value);
        try {
          localStorage.setItem("captcha.history.limit", String(limit));
        } catch (_) {
          /* storage unavailable */
        }
        data = null;
        void load();
      }}
    >
      <option value={25}>25</option>
      <option value={50}>50</option>
      <option value={100}>100</option>
      <option value={200}>200</option>
    </select>
  </label>
  <label class="hint">
    <input
      id="history-mismatches"
      name="history-mismatches"
      type="checkbox"
      bind:checked={mismatchesOnly}
    />
    mismatches only
  </label>
  <button class="secondary" on:click={load} disabled={loading}>Refresh</button>
  {#if loading}<span class="status">scoring…</span>{/if}
</div>

{#if metrics}
  <div class="history-metrics">
    <div><span>exact answer</span><strong>{pct(metrics.exact)}</strong></div>
    <div><span>char accuracy</span><strong>{pct(metrics.char_accuracy)}</strong></div>
    <div><span>mean edits</span><strong>{metrics.mean_distance ?? "—"}</strong></div>
    <div><span>scored</span><strong>{metrics.rows} / {data.total_text}</strong></div>
  </div>
  <p class="hint">
    confidence: high {pct(buckets.high.rate)} ({buckets.high.rows}) ·
    medium {pct(buckets.medium.rate)} ({buckets.medium.rows}) ·
    low {pct(buckets.low.rate)} ({buckets.low.rows})
    {#if metrics.unassisted_rows}
      · unassisted exact {pct(metrics.unassisted_exact)}
      ({metrics.unassisted_rows})
    {/if}
  </p>
{:else if loading}
  <p class="empty">Scoring the latest {limit} samples… first load can take a few seconds.</p>
{:else if error}
  <p class="msg">{error}</p>
{:else}
  <p class="empty">No scored text samples yet.</p>
{/if}

{#if rows.length}
  <div class="history-list">
    {#each rows as row (row.sha256)}
      <div class="history-row">
        <span class:ok={row.exact} class:miss={!row.exact}>{row.exact ? "✓" : "✗"}</span>
        <span class="muted">you</span><code>{row.label}</code>
        <span class="muted">model</span><code>{row.suggestion || "(empty)"}</code>
        <span class="muted">d={row.distance}</span>
        <span class="muted">{bucket(row.confidence)}</span>
        {#if row.assisted}<span class="tag">assisted</span>{/if}
        {#if row.verified}<span class="tag">verified</span>{/if}
        <span class="muted time">{row.captured_at || ""}</span>
      </div>
    {/each}
  </div>
{:else if data && !loading}
  <p class="empty">No rows match the current filter.</p>
{/if}
