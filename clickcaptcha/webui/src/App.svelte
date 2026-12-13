<script>
import { onMount } from "svelte";

let tab = "label";
let mode = "click";
let stats = { queue: 0, labeled_click: 0, labeled_text: 0, fetch: {}, interval: 0, prefetch: 0, calibration: null };
let current = null;
let points = [];
let natural = { w: 0, h: 0 };
let hint = "";
let message = "";
let cooldownTimer = null;

let reviewEntries = [];
let reviewIndex = 0;
let reviewMeta = "";
let reviewMessage = "";
let reviewNatural = { w: 0, h: 0 };
let prediction = null;
let predictionLoading = false;
let predictionError = "";
let predictionSha = "";

let evalOutput = "No run yet.";
let evalMessage = "";
let busy = false;

async function api(path, body) {
  const response = await fetch(path, body === undefined ? {} : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || response.statusText);
  return data;
}

async function refreshStats() {
  try {
    stats = await api("/api/stats");
  } catch (_) {
    /* server restarting */
  }
}

function setTab(next) {
  tab = next;
  if (next === "review") void loadReview();
}

async function loadNext() {
  points = [];
  message = "";
  hint = "Fetching the next image…";
  if (cooldownTimer) {
    clearTimeout(cooldownTimer);
    cooldownTimer = null;
  }
  try {
    const data = await api("/api/next");
    await refreshStats();
    if (!data.image) {
      current = null;
      if (data.daily_cap) {
        hint = "Daily fetch cap reached. Resume tomorrow or raise --max-per-day.";
      } else if (data.error) {
        hint = `Fetch failed: ${data.error} — retrying in ${data.retry_after || 60}s`;
        cooldownTimer = setTimeout(loadNext, Math.min(data.retry_after || 60, 30) * 1000);
      } else if (data.retry_after) {
        hint = `Waiting for the gateway cooldown (${data.retry_after}s)…`;
        cooldownTimer = setTimeout(loadNext, Math.min(data.retry_after, 15) * 1000);
      } else {
        hint = "No unlabeled images left. Configure --profile/--gateway to fetch more.";
      }
      return;
    }
    current = data;
    natural = { w: data.width, h: data.height };
    hint = mode === "click"
      ? "Click the characters in the order shown at the bottom of the image."
      : "Type the code shown in the image.";
  } catch (error) {
    hint = String(error.message || error);
  }
}

function addPoint(event) {
  if (!current || mode !== "click") return;
  const stage = event.currentTarget;
  const img = stage.querySelector("img");
  const rect = img.getBoundingClientRect();
  const x = Math.max(0, Math.min(natural.w - 1,
    Math.round(((event.clientX - rect.left) * natural.w) / rect.width)));
  const y = Math.max(0, Math.min(natural.h - 1,
    Math.round(((event.clientY - rect.top) * natural.h) / rect.height)));
  points = [...points, [x, y]];
}

function undo() { points = points.slice(0, -1); }
function clearPoints() { points = []; }

async function savePoints() {
  if (!current || points.length === 0) return;
  try {
    await api("/api/save", { name: current.name, points });
    await loadNext();
  } catch (error) { message = String(error.message || error); }
}

let textCode = "";
async function saveText() {
  if (!current || !textCode.trim()) return;
  try {
    await api("/api/text", { name: current.name, code: textCode.trim() });
    textCode = "";
    await loadNext();
  } catch (error) { message = String(error.message || error); }
}

async function skip() {
  if (!current) return;
  try {
    await api("/api/skip", { name: current.name });
    await loadNext();
  } catch (error) { message = String(error.message || error); }
}

async function loadReview() {
  reviewMessage = "";
  try {
    const data = await api("/api/labeled/list");
    reviewEntries = data.entries || [];
    reviewIndex = Math.min(reviewIndex, Math.max(0, reviewEntries.length - 1));
    showReview();
  } catch (error) { reviewMessage = String(error.message || error); }
}

function showReview() {
  if (!reviewEntries.length) {
    reviewMeta = "";
    return;
  }
  const entry = reviewEntries[reviewIndex];
  reviewNatural = { w: entry.width || 272, h: entry.height || 192 };
  void loadPrediction(entry);
  reviewMeta = [
    `label: ${entry.label || ""}`,
    `kind: ${entry.kind || "click"}`,
    `points: ${JSON.stringify(entry.points || [])}`,
    `gateway: ${entry.gateway || ""}`,
    `captured: ${entry.captured_at || ""}`,
    `source: ${entry.source || ""}`,
    `sha256: ${entry.image_sha256 || ""}`,
  ].join("\n");
}

function reviewImage(entry) {
  return "/api/labeled/image?sha=" + encodeURIComponent(entry.image_sha256);
}

async function loadPrediction(entry) {
  prediction = null;
  predictionError = "";
  predictionLoading = true;
  const sha = entry.image_sha256;
  predictionSha = sha;
  try {
    const data = await api("/api/labeled/predict", { sha });
    if (predictionSha === sha) prediction = data;
  } catch (error) {
    if (predictionSha === sha) predictionError = String(error.message || error);
  } finally {
    if (predictionSha === sha) predictionLoading = false;
  }
}

async function reviewAction(kind) {
  const entry = reviewEntries[reviewIndex];
  if (!entry) return;
  if (kind === "delete" && !confirm("Delete this labeled sample?")) return;
  try {
    await api(`/api/labeled/${kind}`, { sha: entry.image_sha256 });
    await loadReview();
    await refreshStats();
  } catch (error) { reviewMessage = String(error.message || error); }
}

async function runEvaluation() {
  busy = true;
  evalMessage = "";
  evalOutput = "Running evaluation…";
  try {
    const data = await api("/api/eval", {});
    evalOutput = data.output;
  } catch (error) {
    evalOutput = "";
    evalMessage = String(error.message || error);
  } finally {
    busy = false;
  }
}

async function runCalibration() {
  busy = true;
  evalMessage = "";
  evalOutput = "Running calibration (solver on every sample)…";
  try {
    const data = await api("/api/calibrate", {});
    evalOutput = data.output;
    await refreshStats();
  } catch (error) {
    evalOutput = "";
    evalMessage = String(error.message || error);
  } finally {
    busy = false;
  }
}

function handleKey(event) {
  if (tab !== "label") return;
  if (event.key === "Enter" && mode === "click") {
    event.preventDefault();
    void savePoints();
  }
  if (event.key.toLowerCase() === "s" && event.target.tagName !== "INPUT") {
    event.preventDefault();
    void skip();
  }
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "z") {
    event.preventDefault();
    undo();
  }
}

onMount(async () => {
  const state = await api("/api/state");
  mode = state.mode;
  await refreshStats();
  await loadNext();
});

$: fetchText = stats.fetch && stats.fetch.max
  ? `fetched ${stats.fetch.count || 0}/${stats.fetch.max} today`
  : `fetched ${(stats.fetch && stats.fetch.count) || 0} today`;
$: calibrationText = stats.calibration
  ? ` · threshold ${stats.calibration.threshold}`
  : "";
</script>

<svelte:window on:keydown={handleKey} />

<header>
  <h1>CAPTCHA labeler</h1>
  <span class="stats">
    queue {stats.queue} · labeled {stats.labeled_click} click/{stats.labeled_text} text ·
    {fetchText} · {stats.interval}s · prefetch {stats.prefetch}{calibrationText}
  </span>
  <nav>
    <button class:active={tab === "label"} on:click={() => setTab("label")}>Label</button>
    <button class:active={tab === "review"} on:click={() => setTab("review")}>Review</button>
    <button class:active={tab === "eval"} on:click={() => setTab("eval")}>Evaluate</button>
  </nav>
</header>

<main>
  {#if tab === "label"}
    <p class="hint">{hint}</p>
    {#if !current}
      <p class="empty">
        Waiting for images. Fetching starts automatically when fewer than
        {stats.prefetch} are queued.
      </p>
    {:else}
      <div class="stage" on:click={addPoint} role="presentation">
        <img src={current.image} alt="captcha" draggable="false"
             style={`width:${Math.min(natural.w * 2, 860)}px`} />
        {#each points as point, index}
          <span class="marker"
                style={`left:${(point[0] / natural.w) * 100}%;top:${(point[1] / natural.h) * 100}%`}>
            {index + 1}
          </span>
        {/each}
      </div>
      {#if mode === "click"}
        <div class="toolbar">
          <button class="secondary" on:click={undo} disabled={!points.length}>Undo</button>
          <button class="secondary" on:click={clearPoints} disabled={!points.length}>Clear</button>
          <button class="primary" on:click={savePoints} disabled={!points.length}>Save</button>
          <button class="secondary" on:click={skip}>Skip</button>
          <span class="status">{points.length} point{points.length === 1 ? "" : "s"}</span>
        </div>
      {:else}
        <div class="toolbar">
          <input type="text" bind:value={textCode} placeholder="captcha code" autocomplete="off" />
          <button class="primary" on:click={saveText} disabled={!textCode.trim()}>Save</button>
          <button class="secondary" on:click={skip}>Skip</button>
        </div>
      {/if}
    {/if}
    <p class="msg">{message}</p>
  {:else if tab === "review"}
    <p class="hint">
      Confirmed samples. Green = your clicks, orange = the solver's prediction.
    </p>
    {#if !reviewEntries.length}
      <p class="empty">No labeled samples yet.</p>
    {:else}
      {@const entry = reviewEntries[reviewIndex]}
      <div class="stage review">
        <img src={reviewImage(entry)} alt="labeled captcha" draggable="false"
             style={`width:${Math.min(reviewNatural.w * 2, 860)}px`} />
        {#each entry.points || [] as point, index}
          <span class="marker review"
                style={`left:${(point[0] / reviewNatural.w) * 100}%;top:${(point[1] / reviewNatural.h) * 100}%`}>
            {index + 1}
          </span>
        {/each}
        {#if prediction}
          {#each prediction.coordinates as point, index}
            <span class="marker predicted"
                  title={`error ${prediction.errors[index] ?? "?"} px`}
                  style={`left:${(point[0] / reviewNatural.w) * 100}%;top:${(point[1] / reviewNatural.h) * 100}%`}>
              {index + 1}
            </span>
          {/each}
        {/if}
      </div>
      <pre class="meta">{reviewMeta}</pre>
      {#if predictionLoading}
        <p class="hint">Running the solver on this sample…</p>
      {:else if predictionError}
        <p class="msg">Prediction unavailable: {predictionError}</p>
      {:else if prediction}
        <p class:hint={true}>
          Solver: confidence {prediction.confidence}, {prediction.exact
            ? "accepted"
            : "miss"} (≤{prediction.tolerance}px); errors: [{prediction.errors.join(", ")}] px
        </p>
      {/if}
      <div class="toolbar">
        <button class="secondary" on:click={() => { reviewIndex = Math.max(0, reviewIndex - 1); showReview(); }}
                disabled={reviewIndex === 0}>← Previous</button>
        <button class="secondary" on:click={() => { reviewIndex = Math.min(reviewEntries.length - 1, reviewIndex + 1); showReview(); }}
                disabled={reviewIndex >= reviewEntries.length - 1}>Next →</button>
        <span class="status">{reviewIndex + 1} / {reviewEntries.length}</span>
        <button class="secondary" on:click={() => reviewAction("relabel")}>Move back to queue</button>
        <button class="danger" on:click={() => reviewAction("delete")}>Delete</button>
      </div>
    {/if}
    <p class="msg">{reviewMessage}</p>
  {:else if tab === "eval"}
    <p class="hint">
      Evaluation runs the click solver on every confirmed click sample (point error ≤15 px,
      order included). Calibration sweeps confidence thresholds and stores the best one in
      <code>click/calibration.json</code>; the solver uses it when
      <code>--min-confidence</code> is not given.
    </p>
    <div class="toolbar">
      <button class="primary" on:click={runEvaluation} disabled={busy}>Evaluate dataset</button>
      <button class="secondary" on:click={runCalibration} disabled={busy}>Calibrate threshold</button>
    </div>
    <pre class="out">{evalOutput}</pre>
    <p class="msg">{evalMessage}</p>
  {/if}
</main>
