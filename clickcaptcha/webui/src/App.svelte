<script>
  import { onDestroy, onMount } from "svelte";

  import EvaluateTab from "./components/EvaluateTab.svelte";
  import GalleryTab from "./components/GalleryTab.svelte";
  import Header from "./components/Header.svelte";
  import ToastHost from "./components/ToastHost.svelte";
  import LabelTab from "./components/LabelTab.svelte";
  import ModelsTab from "./components/ModelsTab.svelte";
  import ReviewTab from "./components/ReviewTab.svelte";
import TrainTab from "./components/TrainTab.svelte";
  import { api, setProvider } from "./lib/api.ts";
  import { initI18n, t as i18nT } from "./lib/i18n.ts";
  import { pushToast } from "./lib/toasts.ts";
  import { serializeBoxes } from "./lib/models.ts";
  import {
    activePointIndex,
    nudgePoint,
    removePointAt,
  } from "./lib/pointEditing.ts";

  const TABS = ["label", "review", "gallery", "models", "train", "eval"];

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
  let pendingImageName = "";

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
      return Array.isArray(parsed) ? parsed.slice(0, 3) : [];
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
  let stats = { queue: 0, labeled_click: 0, labeled_text: 0, fetch: {}, interval: 0, prefetch: 0, calibration: null, model_accuracy: null };

  let current = null;
  let points = [];
  let selectedPoint = null;
  let currentBoxes = [];
  let currentPromptChars = "";
  let currentPhotoStart = 0;
  let currentSuggestion = null;
  let natural = { w: 0, h: 0 };
  let hint = "";
  let message = "";
  let cooldownTimer = null;

  const REVIEW_FILTERS = [
    "all",
    "verified",
    "unverified",
    "missing-boxes",
    "auto-boxes",
    "reviewed-boxes",
    "unreviewed-boxes",
  ];

  function storedReviewFilter() {
    try {
      const value = localStorage.getItem("captcha.review.filter");
      if (value && REVIEW_FILTERS.includes(value)) return value;
    } catch (_) {
      /* 存储不可用 */
    }
    return "all";
  }

  let reviewEntries = [];
  let reviewFilter = storedReviewFilter();
  let reviewFilterCounts = {};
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

  let evalOutput = "";
  let evalMessage = "";
  let busy = false;
  let savingPoints = false;
  let reviewBusy = "";
  $: tr = $i18nT;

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
      if (
        mode === "click" &&
        !["all", "missing-boxes", "unreviewed-boxes"].includes(reviewFilter)
      ) {
        reviewFilter = "all";
        try {
          localStorage.setItem("captcha.review.filter", "all");
        } catch (_) {
          /* 存储不可用 */
        }
      }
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
    currentSuggestion = null;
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
    try {
      localStorage.setItem("captcha.review.filter", "all");
    } catch (_) {
      /* 存储不可用 */
    }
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
    currentSuggestion = null;
    message = "";
    hint = tr("label.fetchingNext");
    if (cooldownTimer) {
      clearTimeout(cooldownTimer);
      cooldownTimer = null;
    }
    try {
      const nextPath = pendingImageName
        ? `/api/next?name=${encodeURIComponent(pendingImageName)}`
        : "/api/next";
      pendingImageName = "";
      const data = await api(nextPath);
      await refreshStats();
      if (!data.image) {
        current = null;
        if (data.daily_cap) {
          hint = tr("label.dailyCap");
        } else if (data.paused) {
          hint = tr("label.fetchPausedHint");
        } else if (data.error) {
          hint = tr("label.fetchFailed", { error: data.error, seconds: data.retry_after || 60 });
          cooldownTimer = setTimeout(loadNext, Math.min(data.retry_after || 60, 30) * 1000);
        } else if (data.retry_after) {
          hint = tr("label.cooldown", { seconds: data.retry_after });
          cooldownTimer = setTimeout(loadNext, Math.min(data.retry_after, 15) * 1000);
        } else {
          hint = tr("label.noImages");
        }
        return;
      }
      current = data;
      points = loadPointsDraft(data.name);
      natural = { w: data.width, h: data.height };
      hint = mode === "click"
        ? tr("label.clickHint")
        : tr("label.textHint");
    } catch (error) {
      hint = String(error.message || error);
    }
  }

  function addPoint(point) {
    if (points.length >= 3) return;
    points = [...points, point];
    selectedPoint = points.length - 1;
    persistPoints();
  }

  function undo() {
    if (!points.length) return;
    const result = removePointAt(points, points.length - 1, selectedPoint);
    points = result.points;
    selectedPoint = result.selectedPoint;
    persistPoints();
  }

  function clearPoints() {
    points = [];
    selectedPoint = null;
    persistPoints();
  }

  function setDetectedPoints(nextPoints) {
    points = nextPoints.map((point) => [Number(point[0]), Number(point[1])]);
    selectedPoint = points.length ? points.length - 1 : null;
    persistPoints();
  }

  function updatePoint(index, point) {
    points = points.map((item, currentIndex) =>
      currentIndex === index ? point : item,
    );
    persistPoints();
  }

  function removePoint(index) {
    const result = removePointAt(points, index, selectedPoint);
    points = result.points;
    selectedPoint = result.selectedPoint;
    persistPoints();
  }

  function setBoxes(boxes, promptChars, photoStart) {
    currentBoxes = boxes;
    currentPromptChars = promptChars;
    currentPhotoStart = photoStart;
  }

  async function savePoints() {
    if (!current || points.length === 0 || savingPoints) return;
    savingPoints = true;
    try {
      const payload = {
        name: current.name,
        points,
        boxes: serializeBoxes(currentBoxes),
        prompt_chars: currentPromptChars,
        photo_start: currentPhotoStart,
        boxes_source: currentBoxes.length ? "review" : "auto",
      };
      if (currentSuggestion) payload.suggestion = currentSuggestion;
      await api("/api/save", payload);
      clearPointsDraft(current.name);
      bumpSession();
      pushToast(tr("toast.pointsSaved"), "ok");
      await loadNext();
    } catch (error) {
      message = String(error.message || error);
      pushToast(message, "error", 5000);
    } finally {
      savingPoints = false;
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
      if (data.verified) {
        message = tr("label.verifySaved");
        pushToast(message, "ok");
      } else {
        pushToast(tr("toast.textSaved"), "ok");
      }
      return true;
    } catch (error) {
      message = String(error.message || error);
      pushToast(message, "error", 5000);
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
  $: reviewFilterCounts = REVIEW_FILTERS.reduce((counts, value) => {
    counts[value] = filteredReview(reviewEntries, value).length;
    return counts;
  }, {});
  $: currentReviewSha =
    tab === "review" && visibleReview[reviewIndex]
      ? visibleReview[reviewIndex].image_sha256 || ""
      : "";
  $: if (urlReady)
    syncUrl(
      provider,
      tab,
      currentReviewSha,
      current?.name || "",
      current?.image_sha256 || "",
    );

  function syncUrl(
    currentProvider,
    currentTab,
    reviewSha,
    labelName = "",
    labelSha = "",
  ) {
    try {
      const url = new URL(window.location.href);
      if (currentProvider) url.searchParams.set("provider", currentProvider);
      else url.searchParams.delete("provider");
      url.searchParams.set("tab", currentTab);
      if (currentTab === "review" && reviewSha) {
        url.searchParams.set("sha", reviewSha);
      } else if (currentTab === "label" && labelSha) {
        url.searchParams.set("sha", labelSha);
      } else {
        url.searchParams.delete("sha");
      }
      if (currentTab === "label" && labelName) {
        url.searchParams.set("image", labelName);
      } else {
        url.searchParams.delete("image");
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
    try {
      localStorage.setItem("captcha.review.filter", value);
    } catch (_) {
      /* 存储不可用 */
    }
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
    reviewMessage = tr("msg.noUnreviewed");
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
    if (!entry || reviewBusy) return;
    if (kind === "delete" && !confirm(tr("msg.deleteConfirm"))) return;
    reviewBusy = kind;
    try {
      await api(`/api/labeled/${kind}`, { sha: entry.image_sha256 });
      await loadReview();
      await refreshStats();
      pushToast(
        kind === "delete" ? tr("toast.deleted") : tr("toast.relabeled"),
        "ok",
      );
    } catch (error) {
      reviewMessage = String(error.message || error);
      pushToast(reviewMessage, "error", 5000);
    } finally {
      reviewBusy = "";
    }
  }

  async function toggleFetch() {
    try {
      const data = await api("/api/fetch", { paused: !stats.paused });
      stats = { ...stats, paused: data.paused };
      hint = data.paused ? tr("msg.fetchPaused") : tr("msg.fetchResumed");
      pushToast(hint, "info");
      await refreshStats();
    } catch (error) {
      message = String(error.message || error);
      pushToast(message, "error", 5000);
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
      const allReviewed =
        Array.isArray(boxes) &&
        boxes.length > 0 &&
        boxes.every((box) => Boolean(box.reviewed));
      reviewMessage = tr(
        allReviewed ? "msg.boxesSavedReviewed" : "msg.boxesSaved",
      );
      pushToast(reviewMessage, "ok");
      return data.entry || true;
    } catch (error) {
      reviewMessage = String(error.message || error);
      pushToast(reviewMessage, "error", 5000);
      return false;
    }
  }

  async function correctLabel(label) {
    const entry = filteredReview()[reviewIndex];
    if (!entry) return;
    try {
      await api("/api/labeled/correct", { sha: entry.image_sha256, label });
      reviewMessage = tr("msg.labelUpdated", { label });
      pushToast(reviewMessage, "ok");
      await loadReview();
      await refreshStats();
    } catch (error) {
      reviewMessage = String(error.message || error);
      pushToast(reviewMessage, "error", 5000);
    }
  }

  async function runEvaluation() {
    busy = true;
    evalMessage = "";
    evalOutput = tr("msg.runningEvaluation");
    try {
      const data = await api("/api/eval", {});
      evalOutput = data.output;
    } catch (error) {
      evalOutput = "";
      evalMessage = String(error.message || error);
      pushToast(evalMessage, "error", 5000);
    } finally {
      busy = false;
    }
  }

  async function runPipelineEvaluation() {
    busy = true;
    evalMessage = "";
    evalOutput = tr("msg.runningPipeline");
    try {
      const data = await api("/api/eval-pipeline", { split: "val" });
      evalOutput = data.output;
    } catch (error) {
      evalOutput = "";
      evalMessage = String(error.message || error);
      pushToast(evalMessage, "error", 5000);
    } finally {
      busy = false;
    }
  }

  async function runCalibration() {
    busy = true;
    evalMessage = "";
    evalOutput = tr("msg.runningCalibration");
    try {
      const data = await api("/api/calibrate", {});
      evalOutput = data.output;
      await refreshStats();
    } catch (error) {
      evalOutput = "";
      evalMessage = String(error.message || error);
      pushToast(evalMessage, "error", 5000);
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
      const pointIndex = activePointIndex(points, selectedPoint);
      if (pointIndex < 0) return;
      points = nudgePoint(points, pointIndex, dx * step, dy * step, natural);
      persistPoints();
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
    initI18n();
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
    const urlImage = params.get("image");
    if (urlImage) pendingImageName = urlImage;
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
      paused={Boolean(stats.paused)}
      modelAccuracy={stats.model_accuracy || null}
      saving={savingPoints}
      onToggleFetch={toggleFetch}
      onAddPoint={addPoint}
      onUndo={undo}
      onClear={clearPoints}
      {selectedPoint}
      onSelectPoint={(index) => (selectedPoint = index)}
      onMovePoint={updatePoint}
      onSetPoints={setDetectedPoints}
      onSuggestionChange={(value) => (currentSuggestion = value)}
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
      filterCounts={reviewFilterCounts}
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
      busyAction={reviewBusy}
      onNextUnreviewed={nextUnreviewed}
      editRequest={reviewEditRequest}
      editSha={reviewEditSha}
    />
  {:else if tab === "gallery"}
    <GalleryTab
      {mode}
      {provider}
      onOpen={(sha) => openReviewSample(sha, false)}
      onEdit={(sha) => openReviewSample(sha, true)}
      onOpenLabel={() => {
        setTab("label");
        void loadNext();
      }}
      onChanged={refreshStats}
    />
  {:else if tab === "models"}
    <ModelsTab {provider} />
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

<ToastHost />

{#if showHelp}
  <div class="help-backdrop" on:click={() => (showHelp = false)} role="presentation">
    <div class="help-panel" role="presentation" on:click|stopPropagation>
      <h2>{tr("help.title")}</h2>
      <p>{tr("help.save")}</p>
      <p>{tr("help.ctrlEnter")}</p>
      <p>{tr("help.skipUndo")}</p>
      <p>{tr("help.points")}</p>
      <p>{tr("help.reviewBoxes")}</p>
      <p>{tr("help.more")}</p>
      <p>{tr("help.trainNote")}</p>
      <button class="secondary" on:click={() => (showHelp = false)}>{tr("common.close")}</button>
    </div>
  </div>
{/if}
