<script>
  import { onDestroy } from "svelte";

  import { api } from "../lib/api.js";

  export let provider = "";
  export let version = 0;

  let data = null;
  let loading = false;
  let error = "";
  let timer = null;
  let seq = 0;
  let destroyed = false;
  let expanded = false;
  let mismatchesOnly = false;
  let lastKey = "";
  let limit = storedLimit();

  function storedLimit() {
    try {
      const value = Number(localStorage.getItem("captcha.history.limit"));
      if ([25, 50, 100].includes(value)) return value;
    } catch (_) {
      /* storage unavailable */
    }
    return 25;
  }

  function pct(value) {
    if (value === null || value === undefined) return "—";
    return `${Math.round(value * 1000) / 10}%`;
  }

  function csv(value) {
    const text = String(value ?? "");
    return /[",\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
  }

  function exportMismatches() {
    if (!data) return;
    const rows = data.entries.filter((row) => !row.exact);
    const header = [
      "label",
      "suggestion",
      "distance",
      "confidence",
      "assisted",
      "verified",
      "captured_at",
      "sha256",
    ];
    const lines = [
      header.join(","),
      ...rows.map((row) =>
        [
          row.label,
          row.suggestion,
          row.distance,
          row.confidence,
          row.assisted,
          row.verified,
          row.captured_at,
          row.sha256,
        ]
          .map(csv)
          .join(","),
      ),
    ];
    const blob = new Blob([lines.join("\n")], { type: "text/csv" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `${provider}-mismatches-${new Date().toISOString().slice(0, 10)}.csv`;
    link.click();
    URL.revokeObjectURL(url);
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
        if (!destroyed) timer = setTimeout(load, 5000);
      }
    }
  }

  $: if (provider !== undefined && !destroyed) {
    const key = `${provider}:${version}`;
    if (key !== lastKey) {
      lastKey = key;
      data = null;
      void load();
    }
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

<div class="accuracy-panel">
  <div class="accuracy-head">
    <strong>Model accuracy</strong>
    {#if metrics}
      <span class="metric">exact {pct(metrics.exact)}</span>
      <span class="metric">char {pct(metrics.char_accuracy)}</span>
      <span class="muted">{metrics.rows} scored</span>
      {#if loading}<span class="muted">updating…</span>{/if}
    {:else if loading}
      <span class="muted">scoring the latest {limit}…</span>
    {:else if error}
      <span class="muted">{error}</span>
    {:else}
      <span class="muted">no scored history yet</span>
    {/if}
    <button class="secondary" on:click={() => (expanded = !expanded)}>
      {expanded ? "Hide history" : "Show history"}
    </button>
  </div>

  {#if metrics}
    <p class="hint accuracy-detail">
      high {pct(buckets.high.rate)} ({buckets.high.rows}) ·
      medium {pct(buckets.medium.rate)} ({buckets.medium.rows}) ·
      low {pct(buckets.low.rate)} ({buckets.low.rows})
      {#if metrics.unassisted_rows}
        · unassisted {pct(metrics.unassisted_exact)} ({metrics.unassisted_rows})
      {/if}
    </p>
  {/if}

  {#if expanded}
    <div class="toolbar accuracy-toolbar">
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
      {#if data}<span class="muted">{data.scored} / {data.total_text}</span>{/if}
      <button class="secondary" on:click={exportMismatches} disabled={!data}>
        Export mismatches
      </button>
    </div>
    {#if rows.length}
      <div class="history-list accuracy-list">
        {#each rows as row (row.sha256)}
          <div class="history-row">
            <span class:ok={row.exact} class:miss={!row.exact}>{row.exact ? "✓" : "✗"}</span>
            <span class="muted">you</span><code>{row.label}</code>
            <span class="muted">model</span><code>{row.suggestion || "(empty)"}</code>
            <span class="muted">d={row.distance}</span>
            <span class="muted">{bucket(row.confidence)}</span>
            {#if row.assisted}<span class="tag">assisted</span>{/if}
            {#if row.verified}<span class="tag">verified</span>{/if}
          </div>
        {/each}
      </div>
    {:else if !loading}
      <p class="empty">No rows match the current filter.</p>
    {/if}
  {/if}
</div>
