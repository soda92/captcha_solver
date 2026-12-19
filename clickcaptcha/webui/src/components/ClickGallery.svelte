<script lang="ts">
  import PairPreviews from "./PairPreviews.svelte";
  import { api } from "../lib/api.ts";
  import { t as i18nT } from "../lib/i18n.ts";
  import { summarizeClickGallery } from "../lib/models.ts";
  import type { LabeledEntry, LabeledListResponse } from "../lib/types.ts";
  import type { MessageKey } from "../lib/locales/en.ts";

  export let provider = "";
  export let onOpen: (sha: string) => void = () => {};
  export let onEdit: (sha: string) => void = () => {};
  export let onChanged: () => void = () => {};

  interface SizeOption {
    value: string;
    label: MessageKey;
    cols: number;
    rows: number;
  }

  let entries: LabeledEntry[] = [];
  let loading = false;
  let error = "";
  let message = "";
  const SIZE_OPTIONS: SizeOption[] = [
    { value: "small", label: "gallery.size.small", cols: 4, rows: 3 },
    { value: "medium", label: "gallery.size.medium", cols: 3, rows: 2 },
    { value: "large", label: "gallery.size.large", cols: 2, rows: 2 },
    { value: "xlarge", label: "gallery.size.xlarge", cols: 1, rows: 1 },
  ];
  const FILTER_VALUES = [
    "unreviewed",
    "reviewed",
    "partial",
    "missing-boxes",
    "all",
  ];
  let filter = storedFilter();
  let size = storedSize();
  let bgFilter = storedBgFilter();
  let savingSha = "";
  let lastProvider: string | null = null;
  $: tr = $i18nT;

  $: if (provider !== lastProvider) {
    lastProvider = provider;
    if (provider) void load();
  }

  function storedFilter(): string {
    try {
      const value = localStorage.getItem("captcha.gallery.filter");
      if (value && FILTER_VALUES.includes(value)) return value;
    } catch (_) {
      /* 存储不可用 */
    }
    return "unreviewed";
  }

  function setFilter(value: string): void {
    filter = value;
    try {
      localStorage.setItem("captcha.gallery.filter", value);
    } catch (_) {
      /* 存储不可用 */
    }
  }

  function onFilterChange(event: Event): void {
    const target = event.target as HTMLSelectElement | null;
    if (target) setFilter(target.value);
  }

  function iconCells(option: SizeOption) {
    const cells: Array<{ x: number; y: number; w: number; h: number }> = [];
    const pad = 2;
    const gap = 1.5;
    const cellW = (28 - pad * 2 - (option.cols - 1) * gap) / option.cols;
    const cellH = (20 - pad * 2 - (option.rows - 1) * gap) / option.rows;
    for (let row = 0; row < option.rows; row += 1) {
      for (let col = 0; col < option.cols; col += 1) {
        cells.push({
          x: pad + col * (cellW + gap),
          y: pad + row * (cellH + gap),
          w: cellW,
          h: cellH,
        });
      }
    }
    return cells;
  }

  function storedSize(): string {
    try {
      const value = localStorage.getItem("captcha.gallery.size");
      if (value && ["small", "medium", "large", "xlarge"].includes(value)) {
        return value;
      }
    } catch (_) {
      /* 存储不可用 */
    }
    return "medium";
  }

  function setSize(value: string): void {
    size = value;
    try {
      localStorage.setItem("captcha.gallery.size", value);
    } catch (_) {
      /* 存储不可用 */
    }
  }

  function storedBgFilter(): boolean {
    try {
      return localStorage.getItem("captcha.bgfilter.v2") !== "0";
    } catch (_) {
      return true;
    }
  }

  function toggleBgFilter(event: Event): void {
    const target = event.target as HTMLInputElement | null;
    bgFilter = Boolean(target?.checked);
    try {
      localStorage.setItem("captcha.bgfilter.v2", bgFilter ? "1" : "0");
    } catch (_) {
      /* 存储不可用 */
    }
  }

  function boxStats(entry: LabeledEntry) {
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

  function matchesFilter(entry: LabeledEntry, value = filter): boolean {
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

  $: clickEntries = entries.filter((entry) => entry.kind === "click");
  $: modelStats = summarizeClickGallery(clickEntries);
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

  function imageUrl(entry: LabeledEntry, clean = bgFilter): string {
    return (
      "/api/labeled/image?sha=" +
      encodeURIComponent(entry.image_sha256 || "") +
      "&provider=" +
      encodeURIComponent(provider) +
      (clean ? "&clean=1" : "")
    );
  }

  function dims(entry: LabeledEntry): { w: number; h: number } {
    return {
      w: entry.width || 272,
      h: entry.height || 192,
    };
  }

  function pct(value: number | null | undefined): string {
    if (value === null || value === undefined) return "—";
    return `${(Number(value) * 100).toFixed(1)}%`;
  }

  function errorText(err: unknown): string {
    return err instanceof Error ? err.message : String(err);
  }

  async function load(): Promise<void> {
    loading = true;
    error = "";
    message = "";
    try {
      const data = await api<LabeledListResponse>("/api/labeled/list");
      entries = (data.entries || []).slice().reverse();
    } catch (err) {
      error = errorText(err);
    } finally {
      loading = false;
    }
  }

  async function markReviewed(entry: LabeledEntry): Promise<void> {
    if (savingSha || !entry.image_sha256) return;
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
      const data = await api<{ entry?: LabeledEntry }>("/api/labeled/boxes", {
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
      message = tr("gallery.markedReviewed");
      onChanged();
    } catch (err) {
      error = errorText(err);
    } finally {
      savingSha = "";
    }
  }
</script>

<p class="hint">
  {tr("gallery.hint")}
</p>
{#if clickEntries.length}
  <div class="vone-stats">
    <div class="vone-stat">
      <span>{tr("gallery.modelAccuracy")}</span>
      <strong>{pct(modelStats.rate)}</strong>
      <span>{tr("gallery.modelAcceptedDetail", {
        accepted: modelStats.accepted,
        total: modelStats.assisted,
      })}</span>
    </div>
    <div class="vone-stat">
      <span>{tr("gallery.outcomeAccepted")}</span>
      <strong>{modelStats.accepted}</strong>
    </div>
    <div class="vone-stat">
      <span>{tr("gallery.outcomeEdited")}</span>
      <strong>{modelStats.edited}</strong>
    </div>
    <div class="vone-stat">
      <span>{tr("gallery.modelManual")}</span>
      <strong>{modelStats.manual}</strong>
    </div>
  </div>
{/if}
<div class="toolbar">
  <label class="hint">
    {tr("gallery.filter")}
    <select
      id="gallery-filter"
      name="gallery-filter"
      value={filter}
      on:change={onFilterChange}
    >
      <option value="unreviewed">{tr("gallery.filter.unreviewed", { count: counts.unreviewed })}</option>
      <option value="reviewed">{tr("gallery.filter.reviewed", { count: counts.reviewed })}</option>
      <option value="partial">{tr("gallery.filter.partial", { count: counts.partial })}</option>
      <option value="missing-boxes">{tr("gallery.filter.missing", { count: counts.missing })}</option>
      <option value="all">{tr("gallery.filter.all", { count: counts.all })}</option>
    </select>
  </label>
  <span class="hint">{tr("gallery.size")}</span>
  <div class="icon-toggles" role="group" aria-label={tr("gallery.sizeAria")}>
    {#each SIZE_OPTIONS as option (option.value)}
      <button
        class="secondary icon-toggle"
        class:active={size === option.value}
        title={tr(option.label)}
        aria-label={tr(option.label)}
        aria-pressed={size === option.value}
        on:click={() => setSize(option.value)}
      >
        <svg viewBox="0 0 28 20" aria-hidden="true">
          {#each iconCells(option) as cell}
            <rect x={cell.x} y={cell.y} width={cell.w} height={cell.h} rx="1" />
          {/each}
        </svg>
      </button>
    {/each}
  </div>
  <label class="hint" title={tr("label.bgFilterTitle")}>
    <input
      id="gallery-bg-filter"
      name="gallery-bg-filter"
      type="checkbox"
      checked={bgFilter}
      on:change={toggleBgFilter}
    />
    {tr("label.bgFilter")}
  </label>
  <button class="secondary" on:click={load} disabled={loading}>
    {loading ? tr("common.loading") : tr("common.refresh")}
  </button>
  <span class="status">
    {tr("gallery.status", {
      shown: shown.length,
      reviewed: counts.reviewed,
      unreviewed: counts.unreviewed,
    })}
  </span>
</div>
{#if error}
  <p class="msg">{error}</p>
{/if}
{#if message}
  <p class="msg ok-msg">{message}</p>
{/if}
{#if !loading && !clickEntries.length}
  <p class="empty">{tr("gallery.emptyProvider")}</p>
{:else if !loading && !shown.length}
  <p class="empty">{tr("gallery.emptyFilter")}</p>
{:else}
  <div class={`gallery-grid size-${size}`}>
    {#each shown as entry (entry.image_sha256)}
      {@const stats = boxStats(entry)}
      {@const size = dims(entry)}
      <article class="gallery-card">
        <div
          class="gallery-thumb"
          class:bg-clean={bgFilter}
          style={`aspect-ratio:${size.w}/${size.h}`}
        >
          <img
            src={imageUrl(entry, bgFilter)}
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
            {#each entry.points || [] as point, pointIndex}
              <g>
                <circle
                  cx={point[0]}
                  cy={point[1]}
                  r="6.5"
                  fill="rgba(24, 144, 255, 0.9)"
                  stroke="#fff"
                  stroke-width="1.4"
                />
                <text
                  class="gallery-point-label"
                  x={point[0]}
                  y={point[1]}
                  text-anchor="middle"
                  dy="0.35em"
                >{pointIndex + 1}</text>
              </g>
            {/each}
          </svg>
        </div>
        <div class="gallery-meta">
          <div class="gallery-badges">
            {#if stats.allReviewed}
              <span class="tag ok-tag">{tr("gallery.reviewedTag", { reviewed: stats.reviewed, total: stats.total })}</span>
            {:else if stats.reviewed}
              <span class="tag warn-tag">
                {tr("gallery.partialTag", { reviewed: stats.reviewed, total: stats.total })}
              </span>
            {:else}
              <span class="tag">{tr("gallery.unreviewedTag")}</span>
            {/if}
            {#if stats.missing}
              <span class="tag warn-tag">{tr("gallery.missingTag")}</span>
            {/if}
            {#if entry.suggestion_outcome === "accepted"}
              <span class="tag ok-tag" title={entry.suggestion_model || ""}>
                {tr("gallery.outcomeAccepted")}
              </span>
            {:else if entry.suggestion_outcome === "edited"}
              <span class="tag warn-tag" title={entry.suggestion_model || ""}>
                {tr("gallery.outcomeEdited")}
              </span>
            {/if}
            <span class="tag">{entry.boxes_source || tr("gallery.sourceNone")}</span>
          </div>
          <code class="gallery-sha">{(entry.image_sha256 || "").slice(0, 12)}</code>
        </div>
        {#if (entry.boxes || []).some((box) => box.role === "prompt" || box.target_order != null)}
          <PairPreviews
            boxes={entry.boxes || []}
            image={imageUrl(entry, bgFilter)}
            natural={size}
            chars={Array.isArray(entry.prompt_chars)
              ? entry.prompt_chars.join("")
              : entry.prompt_chars || ""}
          />
        {/if}
        <div class="toolbar gallery-actions">
          <button
            class="secondary"
            on:click={() => onEdit(entry.image_sha256 || "")}
            title={tr("gallery.jumpEditTitle")}
          >{tr("common.edit")}</button>
          <button
            class="secondary"
            on:click={() => onOpen(entry.image_sha256 || "")}
            title={tr("gallery.openTitle")}
          >{tr("common.open")}</button>
          {#if !stats.allReviewed}
            <button
              class="secondary reviewed-toggle"
              on:click={() => markReviewed(entry)}
              disabled={savingSha !== "" || !stats.complete}
              title={stats.complete
                ? tr("gallery.markTitle")
                : tr("gallery.fixFirstTitle")}
            >
              {savingSha === entry.image_sha256
                ? tr("common.saving")
                : tr("gallery.markReviewed")}
            </button>
          {/if}
        </div>
      </article>
    {/each}
  </div>
{/if}
