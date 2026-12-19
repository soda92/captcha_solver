<script>
  import { onDestroy, onMount } from "svelte";

  import { api } from "../lib/api.ts";
  import { t as i18nT } from "../lib/i18n.ts";
  import { pushToast } from "../lib/toasts.ts";

  export let provider = "vone";
  export let onOpen = () => {};
  export let onOpenLabel = () => {};
  export let onChanged = () => {};

  let entries = [];
  let inboxItems = [];
  let stats = null;
  let loading = false;
  let error = "";
  let filter = "all";
  let editSha = "";
  let editLabel = "";
  let savingSha = "";
  let lastProvider = null;
  let refreshTimer = null;
  $: tr = $i18nT;

  $: if (provider !== lastProvider) {
    lastProvider = provider;
    if (refreshTimer) {
      clearTimeout(refreshTimer);
      refreshTimer = null;
    }
    if (provider) void load();
  }

  function scheduleRefresh() {
    if (refreshTimer) {
      clearTimeout(refreshTimer);
      refreshTimer = null;
    }
    if (!stats || !(stats.pending > 0) || stats.error) return;
    refreshTimer = setTimeout(() => {
      refreshTimer = null;
      void refreshGallery();
    }, 1500);
  }

  async function refreshGallery() {
    try {
      const gallery = await api("/api/gallery/text");
      entries = gallery.entries || [];
      stats = gallery.stats || null;
    } catch (err) {
      error = tr("voneGallery.loadFailed", { error: String(err.message || err) });
      return;
    }
    scheduleRefresh();
  }

  $: labeledCount = entries.length;
  $: unlabeledCount = inboxItems.length;
  $: errorCount = entries.filter((row) => row.suggestion != null && !row.exact).length;
  $: verifiedCount = entries.filter((row) => row.verified).length;
  $: unverifiedCount = entries.length - verifiedCount;

  $: filteredEntries = (() => {
    if (filter === "labeled" || filter === "all") return entries;
    if (filter === "errors") return entries.filter((row) => row.suggestion != null && !row.exact);
    if (filter === "verified") return entries.filter((row) => row.verified);
    if (filter === "unverified") return entries.filter((row) => !row.verified);
    return [];
  })();

  $: filteredInbox =
    filter === "unlabeled" || filter === "all" ? inboxItems : [];

  function pct(value) {
    if (value === null || value === undefined) return "—";
    return `${Math.round(value * 1000) / 10}%`;
  }

  function imageUrl(sha) {
    return (
      "/api/labeled/image?sha=" +
      encodeURIComponent(sha) +
      "&provider=" +
      encodeURIComponent(provider)
    );
  }

  function inboxImageUrl(name) {
    return (
      "/api/inbox/image?name=" +
      encodeURIComponent(name) +
      "&provider=" +
      encodeURIComponent(provider)
    );
  }

  function confidenceText(confidence) {
    if (confidence === null || confidence === undefined) return "";
    const level =
      confidence >= -0.45 ? "high" : confidence >= -0.7 ? "medium" : "low";
    return tr("voneGallery.confidence", {
      level: tr(`prediction.level.${level}`),
    });
  }

  async function load(silent = false) {
    if (!silent) loading = true;
    error = "";
    try {
      const [gallery, queue] = await Promise.all([
        api("/api/gallery/text"),
        api("/api/queue"),
      ]);
      entries = gallery.entries || [];
      stats = gallery.stats || null;
      inboxItems = queue.items || [];
      scheduleRefresh();
    } catch (err) {
      error = tr("voneGallery.loadFailed", { error: String(err.message || err) });
      if (!silent) pushToast(error, "error", 5000);
    } finally {
      if (!silent) loading = false;
    }
  }

  function startEdit(row) {
    if (row.verified || savingSha) return;
    editSha = row.sha256;
    editLabel = row.label || "";
  }

  function cancelEdit() {
    editSha = "";
    editLabel = "";
  }

  async function saveLabel(row, value) {
    const label = String(value || "").trim();
    if (!label || savingSha) return;
    savingSha = row.sha256;
    error = "";
    try {
      await api("/api/labeled/correct", { sha: row.sha256, label });
      const message = tr("msg.labelUpdated", { label });
      pushToast(message, "ok");
      editSha = "";
      editLabel = "";
      await load(true);
      onChanged();
    } catch (err) {
      error = String(err.message || err);
      pushToast(error, "error", 5000);
    } finally {
      savingSha = "";
    }
  }

  function onEditKey(event, row) {
    if (event.key === "Enter") {
      event.preventDefault();
      void saveLabel(row, editLabel);
    } else if (event.key === "Escape") {
      cancelEdit();
    }
  }

  onMount(() => {
    if (provider) {
      lastProvider = provider;
      void load();
    }
  });
  onDestroy(() => {
    if (refreshTimer) clearTimeout(refreshTimer);
  });
</script>

<p class="hint">{tr("voneGallery.hint")}</p>
{#if stats}
  <div class="vone-stats">
    <div class="vone-stat">
      <span>{tr("voneGallery.stats.labeled")}</span>
      <strong>{stats.total ?? 0}</strong>
    </div>
    <div class="vone-stat">
      <span>{tr("voneGallery.stats.verified")}</span>
      <strong>{stats.verified ?? 0}</strong>
    </div>
    <div class="vone-stat">
      <span>{tr("voneGallery.stats.unverified")}</span>
      <strong>{stats.unverified ?? 0}</strong>
    </div>
    <div class="vone-stat">
      <span>{tr("voneGallery.stats.inbox")}</span>
      <strong>{unlabeledCount}</strong>
    </div>
    <div class="vone-stat">
      <span>{tr("voneGallery.stats.exact")}</span>
      <strong>{pct(stats.exact)}</strong>
    </div>
    <div class="vone-stat">
      <span>{tr("voneGallery.stats.char")}</span>
      <strong>{pct(stats.char_accuracy)}</strong>
    </div>
    <div class="vone-stat">
      <span>{tr("voneGallery.stats.mismatches")}</span>
      <strong>{stats.mismatches ?? 0}</strong>
    </div>
  </div>
  <p class="hint">
    {tr("voneGallery.sources", {
      list: Object.entries(stats.sources || {})
        .map(([name, count]) => `${name} ${count}`)
        .join(" · ") || "—",
    })}
    · {tr("voneGallery.assisted", {
      assisted: stats.assisted ?? 0,
      manual: stats.manual ?? 0,
    })}
  </p>
  <p class="hint">
    {tr("voneGallery.buckets", {
      high: pct(stats.buckets?.high?.rate),
      medium: pct(stats.buckets?.medium?.rate),
      low: pct(stats.buckets?.low?.rate),
    })}
    · {tr("voneGallery.scored", { scored: stats.scored ?? 0, total: stats.total ?? 0 })}
    {#if stats.pending > 0}
      · {tr("history.updating")}
    {/if}
    {#if !stats.scored && !stats.pending}
      · {tr("voneGallery.noModel")}
    {/if}
  </p>
  {#if stats.error}
    <p class="hint warn">{tr("voneGallery.loadFailed", { error: stats.error })}</p>
  {/if}
{/if}

<div class="toolbar">
  <label class="hint">
    {tr("gallery.filter")}
    <select
      id="vone-gallery-filter"
      name="vone-gallery-filter"
      bind:value={filter}
    >
      <option value="all">{tr("voneGallery.filter.all", { count: labeledCount + unlabeledCount })}</option>
      <option value="labeled">{tr("voneGallery.filter.labeled", { count: labeledCount })}</option>
      <option value="unlabeled">{tr("voneGallery.filter.unlabeled", { count: unlabeledCount })}</option>
      <option value="errors">{tr("voneGallery.filter.errors", { count: errorCount })}</option>
      <option value="verified">{tr("voneGallery.filter.verified", { count: verifiedCount })}</option>
      <option value="unverified">{tr("voneGallery.filter.unverified", { count: unverifiedCount })}</option>
    </select>
  </label>
  <button class="secondary" on:click={() => load()} disabled={loading}>
    {loading ? tr("common.loading") : tr("common.refresh")}
  </button>
  <span class="status">
    {filteredEntries.length + filteredInbox.length}
  </span>
</div>
{#if error}
  <p class="msg">{error}</p>
{/if}

{#if !loading && !entries.length && !inboxItems.length}
  <p class="empty">{tr("voneGallery.emptyLabeled")}</p>
{:else if !loading && !filteredEntries.length && !filteredInbox.length}
  <p class="empty">{filter === "unlabeled"
    ? tr("voneGallery.emptyInbox")
    : tr("voneGallery.emptyFilter")}</p>
{:else}
  {#if filter !== "unlabeled" && filteredEntries.length}
    <div class="gallery-grid size-medium">
      {#each filteredEntries as row (row.sha256)}
        <article class="gallery-card vone-card">
          <div class="gallery-thumb">
            <img
              src={imageUrl(row.sha256)}
              alt={tr("label.captchaAlt")}
              loading="lazy"
              draggable="false"
            />
          </div>
          <div class="gallery-meta">
            <div class="gallery-badges">
              <span class="tag" class:ok-tag={row.verified} class:warn-tag={!row.verified}>
                {row.verified ? tr("voneGallery.verified") : tr("voneGallery.unverified")}
              </span>
              {#if row.assisted}
                <span class="tag">{tr("voneGallery.assistedTag")}</span>
              {/if}
              {#if row.source}
                <span class="tag">{row.source}</span>
              {/if}
            </div>
            <code class="gallery-sha">{row.sha256.slice(0, 12)}</code>
          </div>
          <div class="vone-label-row">
            {#if editSha === row.sha256}
              <input
                class="vone-label-edit code-font"
                type="text"
                bind:value={editLabel}
                on:keydown={(event) => onEditKey(event, row)}
                disabled={savingSha === row.sha256}
              />
              <button
                class="primary"
                on:click={() => saveLabel(row, editLabel)}
                disabled={savingSha === row.sha256 || !editLabel.trim()}
              >{savingSha === row.sha256 ? tr("common.saving") : tr("voneGallery.saveLabel")}</button>
              <button
                class="secondary"
                on:click={cancelEdit}
                disabled={savingSha === row.sha256}
              >{tr("voneGallery.cancel")}</button>
            {:else}
              <span class="vone-label code-font">{row.label || tr("history.empty")}</span>
              <button
                class="secondary"
                on:click={() => startEdit(row)}
                disabled={row.verified}
                title={row.verified
                  ? tr("review.verifiedLockedTitle")
                  : tr("voneGallery.editLabel")}
              >{tr("voneGallery.editLabel")}</button>
            {/if}
          </div>
          <div class="vone-prediction">
            {#if row.suggestion != null}
              <span>{tr("voneGallery.modelPrediction", { text: row.suggestion || tr("history.empty") })}</span>
              <span class="tag" class:ok-tag={row.exact} class:warn-tag={!row.exact}>
                {row.exact
                  ? tr("voneGallery.match")
                  : tr("voneGallery.mismatch", { distance: row.distance })}
              </span>
              {#if row.confidence !== null && row.confidence !== undefined}
                <span class="muted">{confidenceText(row.confidence)}</span>
              {/if}
            {:else}
              <span class="muted">{tr("voneGallery.noPrediction")}</span>
            {/if}
          </div>
          <div class="toolbar gallery-actions">
            {#if !row.verified && row.suggestion && !row.exact}
              <button
                class="secondary"
                on:click={() => saveLabel(row, row.suggestion)}
                disabled={savingSha === row.sha256 || Boolean(editSha)}
              >{tr("voneGallery.useModel")}</button>
            {/if}
            <button class="secondary" on:click={() => onOpen(row.sha256)}>
              {tr("voneGallery.openReview")}
            </button>
          </div>
        </article>
      {/each}
    </div>
  {/if}

  {#if filteredInbox.length}
    <h3 class="vone-inbox-title">{tr("voneGallery.inboxSection", { count: filteredInbox.length })}</h3>
    <div class="gallery-grid size-medium">
      {#each filteredInbox as item (item.name)}
        <article class="gallery-card vone-card">
          <div class="gallery-thumb">
            <img
              src={inboxImageUrl(item.name)}
              alt={tr("queue.captchaAlt", { name: item.name })}
              loading="lazy"
              draggable="false"
            />
          </div>
          <div class="gallery-meta">
            <div class="gallery-badges">
              <span class="tag">{item.name}</span>
              {#if item.verify_expired}
                <span class="tag warn-tag">{tr("queue.verifyExpired")}</span>
              {:else if item.verifiable}
                <span class="tag ok-tag">{tr("queue.verifyReady")}</span>
              {:else}
                <span class="tag">{tr("queue.noVerify")}</span>
              {/if}
            </div>
          </div>
          <div class="vone-prediction">
            {#if item.suggestion?.text}
              <span>{tr("voneGallery.modelPrediction", { text: item.suggestion.text })}</span>
              {#if item.suggestion.confidence !== null && item.suggestion.confidence !== undefined}
                <span class="muted">{confidenceText(item.suggestion.confidence)}</span>
              {/if}
            {:else}
              <span class="muted">{tr("voneGallery.noPrediction")}</span>
            {/if}
          </div>
          <div class="toolbar gallery-actions">
            <button class="primary" on:click={() => onOpenLabel(item)}>
              {tr("voneGallery.labelNow")}
            </button>
          </div>
        </article>
      {/each}
    </div>
  {/if}
{/if}
