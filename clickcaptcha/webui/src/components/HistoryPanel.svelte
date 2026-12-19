<script>
  import { onDestroy } from "svelte";

  import { api } from "../lib/api.ts";
  import { t as i18nT } from "../lib/i18n.ts";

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
  $: tr = $i18nT;

  function storedLimit() {
    try {
      const value = Number(localStorage.getItem("captcha.history.limit"));
      if ([25, 50, 100].includes(value)) return value;
    } catch (_) {
      /* 存储不可用 */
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
    <strong>{tr("history.title")}</strong>
    {#if metrics}
      <span class="metric">{tr("history.exact", { value: pct(metrics.exact) })}</span>
      <span class="metric">{tr("history.char", { value: pct(metrics.char_accuracy) })}</span>
      <span class="muted">{tr("history.scored", { count: metrics.rows })}</span>
      {#if loading}<span class="muted">{tr("history.updating")}</span>{/if}
    {:else if loading}
      <span class="muted">{tr("history.scoring", { limit })}</span>
    {:else if error}
      <span class="muted">{error}</span>
    {:else}
      <span class="muted">{tr("history.none")}</span>
    {/if}
    <button class="secondary" on:click={() => (expanded = !expanded)}>
      {expanded ? tr("history.hide") : tr("history.show")}
    </button>
  </div>

  {#if metrics}
    <p class="hint accuracy-detail">
      {tr("history.high", { rate: pct(buckets.high.rate), rows: buckets.high.rows })} ·
      {tr("history.medium", { rate: pct(buckets.medium.rate), rows: buckets.medium.rows })} ·
      {tr("history.low", { rate: pct(buckets.low.rate), rows: buckets.low.rows })}
      {#if metrics.unassisted_rows}
        · {tr("history.unassisted", { rate: pct(metrics.unassisted_exact), rows: metrics.unassisted_rows })}
      {/if}
    </p>
  {/if}

  {#if expanded}
    <div class="toolbar accuracy-toolbar">
      <label class="hint">
        {tr("history.latest")}
        <select
          id="history-limit"
          name="history-limit"
          value={limit}
          on:change={(event) => {
            limit = Number(event.target.value);
            try {
              localStorage.setItem("captcha.history.limit", String(limit));
            } catch (_) {
              /* 存储不可用 */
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
        {tr("history.mismatchesOnly")}
      </label>
      {#if data}<span class="muted">{data.scored} / {data.total_text}</span>{/if}
      <button class="secondary" on:click={exportMismatches} disabled={!data}>
        {tr("history.exportMismatches")}
      </button>
    </div>
    {#if rows.length}
      <div class="history-list accuracy-list">
        {#each rows as row (row.sha256)}
          <div class="history-row">
            <span class:ok={row.exact} class:miss={!row.exact}>{row.exact ? "✓" : "✗"}</span>
            <span class="muted">{tr("history.you")}</span><code>{row.label}</code>
            <span class="muted">{tr("history.model")}</span><code>{row.suggestion || tr("history.empty")}</code>
            <span class="muted">{tr("history.distance", { distance: row.distance })}</span>
            <span class="muted">{bucket(row.confidence) === "?"
              ? "?"
              : tr(`prediction.level.${bucket(row.confidence)}`)}</span>
            {#if row.assisted}<span class="tag">{tr("history.assisted")}</span>{/if}
            {#if row.verified}<span class="tag">{tr("history.verified")}</span>{/if}
          </div>
        {/each}
      </div>
    {:else if !loading}
      <p class="empty">{tr("history.noRows")}</p>
    {/if}
  {/if}
</div>
