<script>
  export let entries = [];
  export let index = 0;
  export let mode = "click";
  export let provider = "";
  export let filter = "all";
  export let onFilter = () => {};
  export let prediction = null;
  export let predictionLoading = false;
  export let predictionError = "";
  export let message = "";

  export let onPrev = () => {};
  export let onNext = () => {};
  export let onDelete = () => {};
  export let onRelabel = () => {};
  export let onCorrect = () => {};

  $: entry = entries[index];
  $: kind = entry ? entry.kind || mode : "click";
  $: natural = { w: (entry && entry.width) || 272, h: (entry && entry.height) || 192 };
  $: meta = entry
    ? [
        `label: ${entry.label || ""}`,
        `kind: ${kind}`,
        `verified: ${entry.verified ? "yes" : "no"}`,
        `points: ${JSON.stringify(entry.points || [])}`,
        `boxes: ${(entry.boxes || []).length} (${entry.boxes_source || "none"})`,
        `photo_start: ${entry.photo_start ?? ""}`,
        `prompt_chars: ${(entry.prompt_chars || []).join("")}`,
        `gateway: ${entry.gateway || ""}`,
        `captured: ${entry.captured_at || ""}`,
        `source: ${entry.source || ""}`,
        `sha256: ${entry.image_sha256 || ""}`,
      ].join("\n")
    : "";

  function boxLabel(box) {
    if (box.role === "prompt") return `P${box.order ?? ""}`;
    if (box.target_order != null) return `T${box.target_order}`;
    return "G";
  }

  function imageUrl(item) {
    return (
      "/api/labeled/image?sha=" +
      encodeURIComponent(item.image_sha256) +
      "&provider=" +
      encodeURIComponent(provider)
    );
  }
</script>

<p class="hint">
  Confirmed samples. Green = your clicks, orange = the solver's prediction.
  {#if entry?.verified}✓ This sample was verified against the gateway.{/if}
</p>
<div class="toolbar">
  <select
    id="review-filter"
    name="review-filter"
    value={filter}
    on:change={(event) => onFilter(event.target.value)}
  >
    <option value="all">all</option>
    <option value="verified">verified</option>
    <option value="unverified">unverified</option>
    {#if mode === "click"}
      <option value="missing-boxes">missing boxes</option>
      <option value="auto-boxes">auto boxes</option>
      <option value="reviewed-boxes">reviewed boxes</option>
    {/if}
  </select>
  <span class="status">{entries.length} shown</span>
</div>
{#if !entries.length}
  <p class="empty">
    {filter === "all" ? "No labeled samples yet." : `No ${filter} samples.`}
  </p>
{:else if entry}
  <div class="stage review">
    <img src={imageUrl(entry)} alt="labeled captcha" draggable="false"
         style={`width:${Math.min(natural.w * 2, 860)}px`} />
    {#if entry.boxes && entry.boxes.length}
      <svg
        class="box-layer"
        viewBox={`0 0 ${natural.w} ${natural.h}`}
        preserveAspectRatio="none"
      >
        {#each entry.boxes as box}
          <rect
            class="box-rect"
            class:prompt={box.role === "prompt"}
            class:target={box.target_order != null}
            class:glyph={box.role === "glyph" && box.target_order == null}
            x={box.box[0]}
            y={box.box[1]}
            width={box.box[2] - box.box[0] + 1}
            height={box.box[3] - box.box[1] + 1}
          />
          <text class="box-label" x={box.box[0] + 2} y={box.box[1] + 9}>
            {boxLabel(box)}
          </text>
        {/each}
      </svg>
    {/if}
    {#each entry.points || [] as point, i}
      <span class="marker review"
            style={`left:${(point[0] / natural.w) * 100}%;top:${(point[1] / natural.h) * 100}%`}>
        {i + 1}
      </span>
    {/each}
    {#if prediction && prediction.coordinates}
      {#each prediction.coordinates as point, i}
        <span class="marker predicted"
              title={`error ${prediction.errors?.[i] ?? "?"} px`}
              style={`left:${(point[0] / natural.w) * 100}%;top:${(point[1] / natural.h) * 100}%`}>
          {i + 1}
        </span>
      {/each}
    {/if}
  </div>
  <pre class="meta">{meta}</pre>
  {#if predictionLoading}
    <p class="hint">Running the model on this sample…</p>
  {:else if predictionError}
    <p class="msg">Prediction unavailable: {predictionError}</p>
  {:else if prediction && prediction.text !== undefined}
    <p class="hint">
      Model: <strong class="code-font">{prediction.text || "(empty)"}</strong>
      {prediction.exact
        ? "· matches the label"
        : `· ${prediction.distance} edit(s) from the label`}
      {#if prediction.confidence !== undefined}
        · confidence {prediction.confidence} (margin {prediction.margin})
      {/if}
    </p>
  {:else if prediction}
    <p class="hint">
      Solver: confidence {prediction.confidence}, {prediction.exact
        ? "accepted"
        : "miss"} (≤{prediction.tolerance}px); errors: [{(
        prediction.errors || []
      ).join(", ")}] px
    </p>
  {/if}
  <div class="toolbar">
    <button class="secondary" on:click={onPrev} disabled={index === 0}>← Previous</button>
    <button class="secondary" on:click={onNext} disabled={index >= entries.length - 1}>Next →</button>
    <span class="status">{index + 1} / {entries.length}</span>
    {#if kind === "text" && prediction?.text && !prediction.exact}
      <button
        class="secondary"
        on:click={() => onCorrect(prediction.text)}
        disabled={entry.verified}
        title={entry.verified
          ? "verified labels are locked"
          : "replace the stored label with the model output"}
      >
        Use model answer
      </button>
    {/if}
    <button
      class="secondary"
      on:click={onRelabel}
      title="Edit points and boxes in the Label tab"
    >Move back to queue</button>
    <button class="danger" on:click={onDelete}>Delete</button>
  </div>
{/if}
<p class="msg">{message}</p>
