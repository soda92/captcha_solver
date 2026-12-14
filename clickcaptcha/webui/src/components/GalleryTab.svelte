<script>
  import { api } from "../lib/api.js";

  export let provider = "";
  export let onOpen = () => {};
  export let onEdit = () => {};
  export let onChanged = () => {};

  let entries = [];
  let loading = false;
  let error = "";
  let message = "";
  let filter = "unreviewed";
  let size = storedSize();
  let savingSha = "";
  let lastProvider = null;

  $: if (provider !== lastProvider) {
    lastProvider = provider;
    if (provider) void load();
  }

  function storedSize() {
    try {
      const value = localStorage.getItem("captcha.gallery.size");
      if (["small", "medium", "large", "xlarge"].includes(value)) {
        return value;
      }
    } catch (_) {
      /* storage unavailable */
    }
    return "medium";
  }

  function setSize(value) {
    size = value;
    try {
      localStorage.setItem("captcha.gallery.size", value);
    } catch (_) {
      /* storage unavailable */
    }
  }

  function boxStats(entry) {
    const boxes = entry.boxes || [];
    const points = entry.points || [];
    const prompts = boxes.filter((box) => box.role === "prompt").length;
    const targets = boxes.filter((box) => box.target_order != null).length;
    const reviewed = boxes.filter((box) => box.reviewed).length;
    const complete = prompts >= points.length && targets >= points.length;
    return {
      total: boxes.length,
      reviewed,
      complete,
      allReviewed: boxes.length > 0 && reviewed === boxes.length,
      missing: !boxes.length || !complete,
    };
  }

  function matchesFilter(entry, value = filter) {
    const stats = boxStats(entry);
    if (value === "all") return true;
    if (value === "reviewed") return stats.allReviewed;
    if (value === "unreviewed") return !stats.allReviewed;
    if (value === "partial") {
      return stats.reviewed > 0 && !stats.allReviewed;
    }
    if (value === "missing-boxes") return stats.missing;
    return true;
  }

  $: clickEntries = entries.filter(
    (entry) => (entry.kind || "click") === "click",
  );
  $: shown = clickEntries.filter((entry) => matchesFilter(entry, filter));
  $: counts = {
    all: clickEntries.length,
    reviewed: clickEntries.filter((entry) => boxStats(entry).allReviewed)
      .length,
    unreviewed: clickEntries.filter((entry) => !boxStats(entry).allReviewed)
      .length,
    partial: clickEntries.filter((entry) => {
      const stats = boxStats(entry);
      return stats.reviewed > 0 && !stats.allReviewed;
    }).length,
    missing: clickEntries.filter((entry) => boxStats(entry).missing).length,
  };

  function imageUrl(entry) {
    return (
      "/api/labeled/image?sha=" +
      encodeURIComponent(entry.image_sha256) +
      "&provider=" +
      encodeURIComponent(provider)
    );
  }

  function dims(entry) {
    return {
      w: entry.width || 272,
      h: entry.height || 192,
    };
  }

  async function load() {
    loading = true;
    error = "";
    message = "";
    try {
      const data = await api("/api/labeled/list");
      entries = (data.entries || []).slice().reverse();
    } catch (err) {
      error = String(err.message || err);
    } finally {
      loading = false;
    }
  }

  async function markReviewed(entry) {
    if (savingSha) return;
    const stats = boxStats(entry);
    if (!stats.complete || stats.allReviewed) return;
    savingSha = entry.image_sha256;
    error = "";
    message = "";
    try {
      const boxes = (entry.boxes || []).map((box) => ({
        ...box,
        reviewed: true,
      }));
      const data = await api("/api/labeled/boxes", {
        sha: entry.image_sha256,
        boxes,
        prompt_chars: (entry.prompt_chars || []).join(""),
        photo_start: entry.photo_start || 0,
        points: entry.points || [],
      });
      if (data.entry && data.entry.image_sha256) {
        const updated = data.entry;
        entries = entries.map((item) =>
          item.image_sha256 === updated.image_sha256
            ? { ...item, ...updated }
            : item,
        );
      } else {
        await load();
      }
      message = "Marked reviewed.";
      onChanged();
    } catch (err) {
      error = String(err.message || err);
    } finally {
      savingSha = "";
    }
  }
</script>

<p class="hint">
  Glyph box gallery for click samples. Review thumbnails, jump straight into
  edit for incorrect boxes, or mark an obviously correct sample reviewed in
  one click.
</p>
<div class="toolbar">
  <label class="hint">
    filter
    <select
      id="gallery-filter"
      name="gallery-filter"
      value={filter}
      on:change={(event) => (filter = event.target.value)}
    >
      <option value="unreviewed">unreviewed ({counts.unreviewed})</option>
      <option value="reviewed">reviewed ({counts.reviewed})</option>
      <option value="partial">partially reviewed ({counts.partial})</option>
      <option value="missing-boxes">missing boxes ({counts.missing})</option>
      <option value="all">all ({counts.all})</option>
    </select>
  </label>
  <label class="hint">
    size
    <select
      id="gallery-size"
      name="gallery-size"
      value={size}
      on:change={(event) => setSize(event.target.value)}
    >
      <option value="small">small</option>
      <option value="medium">medium</option>
      <option value="large">large</option>
      <option value="xlarge">extra large</option>
    </select>
  </label>
  <button class="secondary" on:click={load} disabled={loading}>
    {loading ? "Loading…" : "Refresh"}
  </button>
  <span class="status">
    {shown.length} shown · {counts.reviewed} reviewed / {counts.unreviewed} unreviewed
  </span>
</div>
{#if error}
  <p class="msg">{error}</p>
{/if}
{#if message}
  <p class="msg ok-msg">{message}</p>
{/if}
{#if !loading && !clickEntries.length}
  <p class="empty">No click samples for this provider.</p>
{:else if !loading && !shown.length}
  <p class="empty">No samples match this filter.</p>
{:else}
  <div class={`gallery-grid size-${size}`}>
    {#each shown as entry (entry.image_sha256)}
      {@const stats = boxStats(entry)}
      {@const size = dims(entry)}
      <article class="gallery-card">
        <div
          class="gallery-thumb"
          style={`aspect-ratio:${size.w}/${size.h}`}
        >
          <img
            src={imageUrl(entry)}
            alt={`sample ${entry.label || entry.image_sha256}`}
            loading="lazy"
            draggable="false"
          />
          <svg
            class="box-layer"
            viewBox={`0 0 ${size.w} ${size.h}`}
            preserveAspectRatio="none"
          >
            {#each entry.boxes || [] as box}
              <rect
                class="box-rect"
                class:prompt={box.role === "prompt"}
                class:target={box.target_order != null}
                class:glyph={box.role === "glyph" && box.target_order == null}
                class:reviewed={box.reviewed}
                x={box.box[0]}
                y={box.box[1]}
                width={box.box[2] - box.box[0] + 1}
                height={box.box[3] - box.box[1] + 1}
              />
            {/each}
            {#each entry.points || [] as point}
              <circle
                cx={point[0]}
                cy={point[1]}
                r="4.5"
                fill="rgba(24, 144, 255, 0.85)"
                stroke="#fff"
                stroke-width="1.5"
              />
            {/each}
          </svg>
        </div>
        <div class="gallery-meta">
          <div class="gallery-badges">
            {#if stats.allReviewed}
              <span class="tag ok-tag">✓ reviewed {stats.reviewed}/{stats.total}</span>
            {:else if stats.reviewed}
              <span class="tag warn-tag">
                {stats.reviewed}/{stats.total} reviewed
              </span>
            {:else}
              <span class="tag">unreviewed</span>
            {/if}
            {#if stats.missing}
              <span class="tag warn-tag">missing boxes</span>
            {/if}
            <span class="tag">{entry.boxes_source || "none"}</span>
          </div>
          <code class="gallery-sha">{entry.image_sha256.slice(0, 12)}</code>
        </div>
        <div class="toolbar gallery-actions">
          <button
            class="secondary"
            on:click={() => onEdit(entry.image_sha256)}
            title="Jump to Review and immediately open Edit points & boxes"
          >Edit</button>
          <button
            class="secondary"
            on:click={() => onOpen(entry.image_sha256)}
            title="Open this sample in Review"
          >Open</button>
          {#if !stats.allReviewed}
            <button
              class="secondary reviewed-toggle"
              on:click={() => markReviewed(entry)}
              disabled={savingSha !== "" || !stats.complete}
              title={stats.complete
                ? "Mark all boxes reviewed without opening Edit"
                : "Fix missing prompt/target boxes with Edit first"}
            >
              {savingSha === entry.image_sha256
                ? "Saving…"
                : "✓ Mark reviewed"}
            </button>
          {/if}
        </div>
      </article>
    {/each}
  </div>
{/if}
