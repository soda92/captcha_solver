<script>
  import { onDestroy, onMount } from "svelte";

  import EvaluateTab from "./components/EvaluateTab.svelte";
  import GalleryTab from "./components/GalleryTab.svelte";
  import Header from "./components/Header.svelte";
  import LabelTab from "./components/LabelTab.svelte";
  import ReviewTab from "./components/ReviewTab.svelte";
import TrainTab from "./components/TrainTab.svelte";
  import { api, setProvider } from "./lib/api.js";

  const TABS = ["label", "review", "gallery", "train", "eval"];

  function storedTab() {
    try {
      const value = localStorage.getItem("captcha.labeler.tab");
      if (TABS.includes(value)) return value;
    } catch (_) {
      /* 存储不可用 */
    }
    return "label";
  }

  function storedTheme() {
    try {
      const value = localStorage.getItem("captcha.labeler.theme");
      if (["auto", "light", "dark"].includes(value)) return value;
    } catch (_) {
      /* 存储不可用 */
    }
    return "dark";
  }

  function applyTheme(value) {
    let resolved = value;
    if (value === "auto") {
      try {
        resolved = matchMedia("(prefers-color-scheme: light)").matches
          ? "light"
          : "dark";
      } catch (_) {
        resolved = "dark";
      }
    }
    document.documentElement.dataset.theme = resolved === "light" ? "light" : "dark";
  }

  let tab = storedTab();
  let theme = storedTheme();
  let providers = [];
  let provider = "";
  let mode = "click";
  let showHelp = false;
  let sessionStart = Date.now();
  let sessionCount = 0;
  let historyVersion = 0;
  let statsTimer = null;
  let urlReady = false;

  function setTheme(next) {
    theme = next;
    applyTheme(next);
    try {
      localStorage.setItem("captcha.labeler.theme", next);
    } catch (_) {
      /* 存储不可用 */
    }
  }

  function bumpSession() {
    sessionCount += 1;
  }

  $: sessionPerMinute = (() => {
    const minutes = Math.max(1 / 60, (Date.now() - sessionStart) / 60000);
    return Math.round((sessionCount / minutes) * 10) / 10;
  })();

  function draftKey(name) {
    return `captcha.draft.points.${name}`;
  }

  function loadPointsDraft(name) {
    try {
      const raw = localStorage.getItem(draftKey(name));
      const parsed = raw ? JSON.parse(raw) : [];
      return Array.isArray(parsed) ? parsed : [];
    } catch (_) {
      return [];
    }
  }

  function persistPoints() {
    if (!current) return;
    try {
      if (points.length) {
        localStorage.setItem(draftKey(current.name), JSON.stringify(points));
      } else {
        localStorage.removeItem(draftKey(current.name));
      }
    } catch (_) {
      /* 存储不可用 */
    }
  }

  function clearPointsDraft(name) {
    try {
      localStorage.removeItem(draftKey(name));
    } catch (_) {
      /* 存储不可用 */
    }
  }

  let verifyEnabled = false;
  let stats = { queue: 0, labeled_click: 0, labeled_text: 0, fetch: {}, interval: 0, prefetch: 0, calibration: null };

  let current = null;
  let points = [];
  let selectedPoint = null;
  let currentBoxes = [];
  let currentPromptChars = "";
  let currentPhotoStart = 0;
  let natural = { w: 0, h: 0 };
  let hint = "";
  let message = "";
  let cooldownTimer = null;

  let reviewEntries = [];
  let reviewFilter = "all";
  let visibleReview = [];
  let reviewIndex = 0;
  let reviewMessage = "";
  let reviewEditSha = "";
  let reviewEditRequest = 0;
  let boxEditActive = false;
  let queueViewActive = false;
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
      /* 服务器正在重启 */
    }
  }

  function storedProvider() {
    try {
      return localStorage.getItem("captcha.labeler.provider") || "";
    } catch (_) {
      return "";
    }
  }

  async function applyProvider(name) {
    provider = name;
    setProvider(name);
    try {
      localStorage.setItem("captcha.labeler.provider", name);
    } catch (_) {
      /* 存储不可用 */
    }
    try {
      const state = await api("/api/state");
      providers = state.providers || providers;
      mode = state.mode;
      verifyEnabled = Boolean(state.verify);
    } catch (_) {
      /* 服务器正在重启 */
    }
    reviewEntries = [];
    reviewIndex = 0;
    prediction = null;
    predictionLoading = false;
    predictionError = "";
    current = null;
    points = [];
    selectedPoint = null;
    currentBoxes = [];
    currentPromptChars = "";
    currentPhotoStart = 0;
    await refreshStats();
    await loadNext();
    if (tab === "review") await loadReview();
  }

  function setTab(next) {
    boxEditActive = false;
    queueViewActive = false;
    tab = next;
    try {
      localStorage.setItem("captcha.labeler.tab", next);
    } catch (_) {
      /* 存储不可用 */
    }
    if (next === "review") void loadReview();
  }

  async function openReviewSample(sha, edit = false) {
    tab = "review";
    try {
      localStorage.setItem("captcha.labeler.tab", "review");
    } catch (_) {
      /* 存储不可用 */
    }
    reviewFilter = "all";
    reviewMessage = "";
    await loadReview();
    const list = filteredReview();
    const idx = list.findIndex((entry) => entry.image_sha256 === sha);
    if (idx >= 0) {
      reviewIndex = idx;
      showReview();
      if (edit) {
        reviewEditSha = sha;
        reviewEditRequest += 1;
      }
    }
  }

  async function loadNext() {
    points = [];
    selectedPoint = null;
    currentBoxes = [];
    currentPromptChars = "";
    currentPhotoStart = 0;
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
        } else if (data.paused) {
          hint = "Automatic fetching is paused. Press Resume in the header.";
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
      points = loadPointsDraft(data.name);
      natural = { w: data.width, h: data.height };
      hint = mode === "click"
        ? "Click the characters in order. Click a marker to select it; drag or use arrow keys to move it; Delete removes it."
        : "Type the code shown in the image.";
    } catch (error) {
      hint = String(error.message || error);
    }
  }

  function addPoint(point) {
    points = [...points, point];
    selectedPoint = points.length - 1;
    persistPoints();
  }

  function undo() {
    points = points.slice(0, -1);
    if (selectedPoint !== null && selectedPoint >= points.length) {
      selectedPoint = points.length ? points.length - 1 : null;
    }
    persistPoints();
  }

  function clearPoints() {
    points = [];
    selectedPoint = null;
    persistPoints();
  }

  function updatePoint(index, point) {
    points = points.map((item, currentIndex) =>
      currentIndex === index ? point : item,
    );
    persistPoints();
  }

  function removePoint(index) {
    points = points.filter((_, currentIndex) => currentIndex !== index);
    if (selectedPoint === index) {
      selectedPoint = points.length ? Math.min(index, points.length - 1) : null;
    } else if (selectedPoint !== null && selectedPoint > index) {
      selectedPoint -= 1;
    }
    persistPoints();
  }

  function setBoxes(boxes, promptChars, photoStart) {
    currentBoxes = boxes;
    currentPromptChars = promptChars;
    currentPhotoStart = photoStart;
  }

  async function savePoints() {
    if (!current || points.length === 0) return;
    try {
      await api("/api/save", {
        name: current.name,
        points,
        boxes: currentBoxes,
        prompt_chars: currentPromptChars,
        photo_start: currentPhotoStart,
        boxes_source: currentBoxes.length ? "review" : "auto",
      });
      clearPointsDraft(current.name);
      bumpSession();
      await loadNext();
    } catch (error) {
      message = String(error.message || error);
    }
  }

  async function saveText(code, verify = false, usedSuggestion = false) {
    if (!current) return false;
    try {
      const data = await api("/api/text", {
        name: current.name,
        code,
        verify,
        used_suggestion: usedSuggestion,
      });
      bumpSession();
      historyVersion += 1;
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
      clearPointsDraft(current.name);
      await loadNext();
    } catch (error) {
      message = String(error.message || error);
    }
  }

  async function handleQueueChanged(saved) {
    if (saved) {
      bumpSession();
      historyVersion += 1;
    }
    await loadNext();
  }

  function filteredReview(entries = reviewEntries, filter = reviewFilter) {
    return entries.filter((entry) => {
      if (filter === "all") return true;
      if (filter === "verified") return Boolean(entry.verified);
      if (filter === "unverified") return !entry.verified;
      const boxes = entry.boxes || [];
      const points = entry.points || [];
      const prompts = boxes.filter((box) => box.role === "prompt").length;
      const targets = boxes.filter((box) => box.target_order != null).length;
      if (filter === "missing-boxes") {
        return (
          !boxes.length ||
          (entry.kind || "click") === "click" &&
            (prompts < points.length || targets < points.length)
        );
      }
      if (filter === "auto-boxes") return entry.boxes_source === "auto";
      if (filter === "reviewed-boxes") return entry.boxes_source === "review";
      if (filter === "unreviewed-boxes") {
        return boxes.some((box) => !box.reviewed);
      }
      return true;
    });
  }

  $: visibleReview = filteredReview(reviewEntries, reviewFilter);
  $: currentReviewSha =
    tab === "review" && visibleReview[reviewIndex]
      ? visibleReview[reviewIndex].image_sha256 || ""
      : "";
  $: if (urlReady) syncUrl(provider, tab, currentReviewSha);

  function syncUrl(currentProvider, currentTab, reviewSha) {
    try {
      const url = new URL(window.location.href);
      if (currentProvider) url.searchParams.set("provider", currentProvider);
      else url.searchParams.delete("provider");
      url.searchParams.set("tab", currentTab);
      if (currentTab === "review" && reviewSha) {
        url.searchParams.set("sha", reviewSha);
      } else {
        url.searchParams.delete("sha");
      }
      if (url.href !== window.location.href) {
        window.history.replaceState(null, "", url.toString());
      }
    } catch (_) {
      /* 历史记录不可用 */
    }
  }

  async function loadReview() {
    reviewMessage = "";
    try {
      const data = await api("/api/labeled/list");
      reviewEntries = data.entries || [];
      const list = filteredReview();
      reviewIndex = Math.min(reviewIndex, Math.max(0, list.length - 1));
      showReview();
    } catch (error) {
      reviewMessage = String(error.message || error);
    }
  }

  function showReview() {
    const list = filteredReview();
    if (!list.length) {
      prediction = null;
      predictionLoading = false;
      predictionError = "";
      return;
    }
    void loadPrediction(list[reviewIndex]);
  }

  function setReviewFilter(value) {
    reviewFilter = value;
    reviewIndex = 0;
    prediction = null;
    predictionLoading = false;
    predictionError = "";
    showReview();
  }

  function nextUnreviewed() {
    const list = filteredReview();
    if (!list.length) return;
    const hasUnreviewed = (entry) => {
      const boxes = entry.boxes || [];
      const points = entry.points || [];
      const prompts = boxes.filter((box) => box.role === "prompt").length;
      const targets = boxes.filter(
        (box) => box.target_order != null,
      ).length;
      if ((entry.kind || "click") === "click") {
        if (!boxes.length || prompts < points.length || targets < points.length) {
          return true;
        }
      }
      return boxes.some((box) => !box.reviewed);
    };
    for (let step = 1; step <= list.length; step += 1) {
      const idx = (reviewIndex + step) % list.length;
      if (hasUnreviewed(list[idx])) {
        reviewIndex = idx;
        reviewMessage = "";
        showReview();
        return;
      }
    }
    reviewMessage = "No unreviewed samples in this filter.";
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
    const entry = filteredReview()[reviewIndex];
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

  async function toggleFetch() {
    try {
      const data = await api("/api/fetch", { paused: !stats.paused });
      stats = { ...stats, paused: data.paused };
      hint = data.paused ? "Automatic fetching is paused." : "Fetching resumed.";
      await refreshStats();
    } catch (error) {
      message = String(error.message || error);
    }
  }

  async function saveReviewBoxes(sha, boxes, promptChars, photoStart, points) {
    try {
      const data = await api("/api/labeled/boxes", {
        sha,
        boxes,
        prompt_chars: promptChars,
        photo_start: photoStart,
        points,
      });
      await loadReview();
      await refreshStats();
      reviewMessage = "Boxes saved and marked reviewed.";
      return data.entry || true;
    } catch (error) {
      reviewMessage = String(error.message || error);
      return false;
    }
  }

  async function correctLabel(label) {
    const entry = filteredReview()[reviewIndex];
    if (!entry) return;
    try {
      await api("/api/labeled/correct", { sha: entry.image_sha256, label });
      reviewMessage = `Label updated to ${label}.`;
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

  async function runPipelineEvaluation() {
    busy = true;
    evalMessage = "";
    evalOutput = "Running YOLO pipeline on validation split…";
    try {
      const data = await api("/api/eval-pipeline", { split: "val" });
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
    if (event.defaultPrevented) return;
    if (event.key === "Escape") {
      showHelp = false;
      return;
    }
    const typing = ["INPUT", "TEXTAREA", "SELECT"].includes(
      event.target.tagName,
    );
    const isCodeInput =
      event.target.id === "captcha-code" ||
      Boolean(event.target.classList?.contains("captcha-code-input"));
    const helpKey =
      event.key === "?" &&
      (!typing ||
        (tab === "label" && mode === "text" && isCodeInput));
    if (helpKey) {
      event.preventDefault();
      showHelp = !showHelp;
      return;
    }
    if (boxEditActive) return;
    if (event.key === "Enter" && mode === "click" && tab === "label") {
      event.preventDefault();
      void savePoints();
    }
    if (
      tab === "label" &&
      mode === "click" &&
      selectedPoint !== null &&
      !typing &&
      (event.key === "Delete" || event.key === "Backspace")
    ) {
      event.preventDefault();
      removePoint(selectedPoint);
      return;
    }
    const arrows = {
      ArrowLeft: [-1, 0],
      ArrowRight: [1, 0],
      ArrowUp: [0, -1],
      ArrowDown: [0, 1],
    };
    if (
      tab === "label" &&
      mode === "click" &&
      points.length &&
      arrows[event.key] &&
      !typing
    ) {
      event.preventDefault();
      const [dx, dy] = arrows[event.key];
      const step = event.shiftKey ? 5 : 1;
      const pointIndex =
        selectedPoint !== null && selectedPoint < points.length
          ? selectedPoint
          : points.length - 1;
      const currentPoint = points[pointIndex];
      const nx = Math.max(0, Math.min(natural.w - 1, currentPoint[0] + dx * step));
      const ny = Math.max(0, Math.min(natural.h - 1, currentPoint[1] + dy * step));
      updatePoint(pointIndex, [nx, ny]);
      return;
    }
    if (tab !== "label" || queueViewActive) return;
    if (
      event.key.toLowerCase() === "s" &&
      !["INPUT", "TEXTAREA", "SELECT"].includes(event.target.tagName)
    ) {
      event.preventDefault();
      void skip();
    }
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "z") {
      event.preventDefault();
      undo();
    }
  }

  onMount(async () => {
    applyTheme(theme);
    const params = new URLSearchParams(window.location.search);
    const urlTab = params.get("tab");
    if (TABS.includes(urlTab)) {
      tab = urlTab;
      try {
        localStorage.setItem("captcha.labeler.tab", urlTab);
      } catch (_) {
        /* 存储不可用 */
      }
    }
    const state = await api("/api/state");
    providers = state.providers || [];
    const urlProvider = params.get("provider");
    const saved = storedProvider();
    const chosen =
      urlProvider && providers.some((item) => item.provider === urlProvider)
        ? urlProvider
        : providers.some((item) => item.provider === saved)
          ? saved
          : state.provider || (providers[0] && providers[0].provider) || "";
    await applyProvider(chosen);
    const urlSha = params.get("sha");
    if (urlSha && tab === "review") {
      const list = filteredReview();
      const idx = list.findIndex((entry) => entry.image_sha256 === urlSha);
      if (idx >= 0) {
        reviewIndex = idx;
        showReview();
      }
    }
    urlReady = true;
    syncUrl(provider, tab, currentReviewSha);
    statsTimer = setInterval(refreshStats, 2000);
  });

  onDestroy(() => {
    if (statsTimer) clearInterval(statsTimer);
  });
</script>

<svelte:window on:keydown={handleKey} />

<Header
  {stats}
  {tab}
  {theme}
  {providers}
  {provider}
  paused={Boolean(stats.paused)}
  cooldown={stats.cooldown || 0}
  session={{ count: sessionCount, perMinute: sessionPerMinute }}
  on:select={(event) => setTab(event.detail)}
  on:theme={(event) => setTheme(event.detail)}
  on:toggleFetch={toggleFetch}
  on:help={() => (showHelp = true)}
  on:provider={(event) => {
    void applyProvider(event.detail);
  }}
/>

<main>
  {#if tab === "label"}
    <LabelTab
      {mode}
      {provider}
      {historyVersion}
      {current}
      {natural}
      {points}
      {hint}
      {message}
      {verifyEnabled}
      prefetch={stats.prefetch}
      queue={stats.queue || 0}
      onAddPoint={addPoint}
      onUndo={undo}
      onClear={clearPoints}
      {selectedPoint}
      onSelectPoint={(index) => (selectedPoint = index)}
      onMovePoint={updatePoint}
      onRemovePoint={removePoint}
      onSave={savePoints}
      onSkip={skip}
      onTextSave={saveText}
      onBoxesChange={setBoxes}
      onBoxEditChange={(value) => (boxEditActive = value)}
      onQueueChanged={handleQueueChanged}
      onTextViewChange={(value) => (queueViewActive = value)}
    />
  {:else if tab === "review"}
    <ReviewTab
      entries={visibleReview}
      {provider}
      filter={reviewFilter}
      onFilter={setReviewFilter}
      index={reviewIndex}
      {mode}
      {prediction}
      {predictionLoading}
      {predictionError}
      message={reviewMessage}
      onPrev={() => { reviewIndex = Math.max(0, reviewIndex - 1); showReview(); }}
      onNext={() => {
        const list = filteredReview();
        reviewIndex = Math.min(list.length - 1, reviewIndex + 1);
        showReview();
      }}
      onDelete={() => reviewAction("delete")}
      onRelabel={() => reviewAction("relabel")}
      onCorrect={correctLabel}
      onSaveBoxes={saveReviewBoxes}
      onNextUnreviewed={nextUnreviewed}
      editRequest={reviewEditRequest}
      editSha={reviewEditSha}
    />
  {:else if tab === "gallery"}
    <GalleryTab
      {provider}
      onOpen={(sha) => openReviewSample(sha, false)}
      onEdit={(sha) => openReviewSample(sha, true)}
      onChanged={refreshStats}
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
      onPipeline={runPipelineEvaluation}
    />
  {/if}
</main>

{#if showHelp}
  <div class="help-backdrop" on:click={() => (showHelp = false)} role="presentation">
    <div class="help-panel" role="presentation" on:click|stopPropagation>
      <h2>Keyboard</h2>
      <p><kbd>Enter</kbd> save (click mode / text code)</p>
      <p><kbd>Ctrl</kbd>+<kbd>Enter</kbd> verify high-confidence text suggestion</p>
      <p><kbd>S</kbd> skip · <kbd>Ctrl</kbd>+<kbd>Z</kbd> undo clicks</p>
      <p>
        <kbd>←↑↓→</kbd> nudge the selected/last click (Shift = 5 px) ·
        click a numbered marker to select, drag to move ·
        <kbd>Delete</kbd> removes the selected point · right-click a marker also removes it
      </p>
      <p>
        <strong>Review:</strong> <kbd>R</kbd> mark current reviewed ·
        <kbd>E</kbd> edit · <kbd>U</kbd> next unreviewed ·
        <strong>Box edit:</strong> <kbd>Tab</kbd>/<kbd>Shift</kbd>+<kbd>Tab</kbd>
        next/prev box · <kbd>←↑↓→</kbd> nudge box (Shift = 5 px) ·
        <kbd>Ctrl</kbd>+<kbd>←↑↓→</kbd> resize box ·
        <kbd>P</kbd> prompt/glyph · <kbd>O</kbd> prompt order ·
        <kbd>T</kbd> target order · <kbd>R</kbd> reviewed ·
        <kbd>A</kbd> mark all reviewed · <kbd>H</kbd> hide reviewed ·
        <kbd>N</kbd> draw box · <kbd>Delete</kbd> remove box ·
        <kbd>Ctrl</kbd>+<kbd>Z</kbd> undo (Review) · <kbd>Ctrl</kbd>+<kbd>S</kbd> save ·
        <kbd>E</kbd> toggle edit (Label) · <kbd>Esc</kbd> cancel
      </p>
      <p><kbd>?</kbd> this help · <kbd>Esc</kbd> close</p>
      <p>
        <strong>Train tab:</strong> only “Train VONE” trains the VONE model; the
        other three train the aTrust click solver.
      </p>
      <button class="secondary" on:click={() => (showHelp = false)}>Close</button>
    </div>
  </div>
{/if}
