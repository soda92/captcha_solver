<script>
  import { onMount } from "svelte";

  import EvaluateTab from "./components/EvaluateTab.svelte";
  import Header from "./components/Header.svelte";
  import LabelTab from "./components/LabelTab.svelte";
  import ReviewTab from "./components/ReviewTab.svelte";
import TrainTab from "./components/TrainTab.svelte";
  import { api } from "./lib/api.js";

  const TABS = ["label", "review", "train", "eval"];

  function storedTab() {
    try {
      const value = localStorage.getItem("captcha.labeler.tab");
      if (TABS.includes(value)) return value;
    } catch (_) {
      /* storage unavailable */
    }
    return "label";
  }

  function storedTheme() {
    try {
      const value = localStorage.getItem("captcha.labeler.theme");
      if (value === "light" || value === "dark") return value;
    } catch (_) {
      /* storage unavailable */
    }
    return "dark";
  }

  let tab = storedTab();
  let theme = storedTheme();
  let mode = "click";

  function setTheme(next) {
    theme = next;
    document.documentElement.dataset.theme = next;
    try {
      localStorage.setItem("captcha.labeler.theme", next);
    } catch (_) {
      /* storage unavailable */
    }
  }
  let verifyEnabled = false;
  let stats = { queue: 0, labeled_click: 0, labeled_text: 0, fetch: {}, interval: 0, prefetch: 0, calibration: null };

  let current = null;
  let points = [];
  let natural = { w: 0, h: 0 };
  let hint = "";
  let message = "";
  let cooldownTimer = null;

  let reviewEntries = [];
  let reviewIndex = 0;
  let reviewMessage = "";
  let prediction = null;
  let predictionLoading = false;
  let predictionError = "";
  let predictionSha = "";

  let evalOutput = "No run yet.";
  let evalMessage = "";
  let busy = false;

  async function refreshStats() {
    try {
      stats = await api("/api/stats");
    } catch (_) {
      /* server restarting */
    }
  }

  function setTab(next) {
    tab = next;
    try {
      localStorage.setItem("captcha.labeler.tab", next);
    } catch (_) {
      /* storage unavailable */
    }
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

  function addPoint(point) {
    points = [...points, point];
  }

  function undo() {
    points = points.slice(0, -1);
  }

  function clearPoints() {
    points = [];
  }

  async function savePoints() {
    if (!current || points.length === 0) return;
    try {
      await api("/api/save", { name: current.name, points });
      await loadNext();
    } catch (error) {
      message = String(error.message || error);
    }
  }

  async function saveText(code, verify = false) {
    if (!current) return false;
    try {
      const data = await api("/api/text", {
        name: current.name,
        code,
        verify,
      });
      await loadNext();
      if (data.verified) message = "Verified against the gateway.";
      return true;
    } catch (error) {
      message = String(error.message || error);
      return false;
    }
  }

  async function skip() {
    if (!current) return;
    try {
      await api("/api/skip", { name: current.name });
      await loadNext();
    } catch (error) {
      message = String(error.message || error);
    }
  }

  async function loadReview() {
    reviewMessage = "";
    try {
      const data = await api("/api/labeled/list");
      reviewEntries = data.entries || [];
      reviewIndex = Math.min(reviewIndex, Math.max(0, reviewEntries.length - 1));
      showReview();
    } catch (error) {
      reviewMessage = String(error.message || error);
    }
  }

  function showReview() {
    if (!reviewEntries.length) return;
    void loadPrediction(reviewEntries[reviewIndex]);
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
    } catch (error) {
      reviewMessage = String(error.message || error);
    }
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
    verifyEnabled = Boolean(state.verify);
    await refreshStats();
    await loadNext();
  });
</script>

<svelte:window on:keydown={handleKey} />

<Header {stats} {tab} {theme} on:select={(event) => setTab(event.detail)} on:theme={(event) => setTheme(event.detail)} />

<main>
  {#if tab === "label"}
    <LabelTab
      {mode}
      {current}
      {natural}
      {points}
      {hint}
      {message}
      {verifyEnabled}
      prefetch={stats.prefetch}
      onAddPoint={addPoint}
      onUndo={undo}
      onClear={clearPoints}
      onSave={savePoints}
      onSkip={skip}
      onTextSave={saveText}
    />
  {:else if tab === "review"}
    <ReviewTab
      entries={reviewEntries}
      index={reviewIndex}
      {prediction}
      {predictionLoading}
      {predictionError}
      message={reviewMessage}
      onPrev={() => { reviewIndex = Math.max(0, reviewIndex - 1); showReview(); }}
      onNext={() => { reviewIndex = Math.min(reviewEntries.length - 1, reviewIndex + 1); showReview(); }}
      onDelete={() => reviewAction("delete")}
      onRelabel={() => reviewAction("relabel")}
    />
  {:else if tab === "train"}
    <TrainTab />
  {:else if tab === "eval"}
    <EvaluateTab
      output={evalOutput}
      message={evalMessage}
      {busy}
      onEvaluate={runEvaluation}
      onCalibrate={runCalibration}
    />
  {/if}
</main>
