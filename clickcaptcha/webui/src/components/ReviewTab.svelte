<script>
  import OverlapStack from "./OverlapStack.svelte";
  import PairPreviews from "./PairPreviews.svelte";
  import {
    applyTargetAssignments,
    boxLabel,
    boxesAtPoint,
    clampBox,
    nextPromptOrder,
    nextTargetOrder,
    pickOverlapBox,
  } from "../lib/boxInteraction.ts";
  import { api } from "../lib/api.ts";
  import { t as i18nT } from "../lib/i18n.ts";
  import { normalizeBox, serializeBoxes } from "../lib/models.ts";
  import { pushToast } from "../lib/toasts.ts";

  export let entries = [];
  export let index = 0;
  export let mode = "click";
  export let provider = "";
  export let filter = "all";
  export let filterCounts = {};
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
  export let busyAction = "";
  export let onSaveBoxes = async () => false;
  export let onNextUnreviewed = () => {};
  export let editRequest = 0;
  export let editSha = "";

  let imgEl = null;
  let svgEl = null;
  let boxes = [];
  let points = [];
  let pointDrag = null;
  let boxSeq = 0;
  let loadedSha = "";
  let selectedBox = null;
  let editing = false;
  let drawBox = false;
  let drawing = null;
  let dragging = null;
  let promptChars = "";
  let photoStart = 0;
  let saving = false;
  let redetecting = false;
  let hideReviewed = false;
  let undoStack = [];
  let redoStack = [];
  let quickSaving = false;
  let copiedLink = false;
  let lastEditRequest = -1;
  let hoverPoint = null;
  let loadedNatural = { w: 0, h: 0 };
  let bgFilter = storedBgFilter();
  let bgFiltered = "";
  let bgFilterSha = "";
  let bgFilterSeq = 0;
  $: tr = $i18nT;
  $: overlapStack =
    editing && hoverPoint
      ? [...boxesAtPoint(hoverPoint, shownBoxes)].reverse()
      : [];

  $: entry = entries[index];
  $: kind = entry ? entry.kind || mode : "click";
  $: natural =
    loadedNatural.w && loadedNatural.h
      ? loadedNatural
      : { w: (entry && entry.width) || 272, h: (entry && entry.height) || 192 };
  $: pointCount = points.length;
  $: entrySha = entry ? entry.image_sha256 || "" : "";
  $: if (entrySha !== loadedSha) {
    loadedSha = entrySha;
    loadedNatural = { w: 0, h: 0 };
    editing = false;
    saving = false;
    quickSaving = false;
    drawBox = false;
    drawing = null;
    dragging = null;
    selectedBox = null;
    bgFiltered = "";
    bgFilterSha = "";
    bgFilterSeq += 1;
    loadBoxesFromEntry(entry);
    if (bgFilter && kind === "click" && entrySha) void loadBgFiltered(entrySha);
  }

  function storedBgFilter() {
    try {
      return localStorage.getItem("captcha.bgfilter.v2") !== "0";
    } catch (_) {
      return true;
    }
  }

  function onImageLoad(event) {
    const image = event.currentTarget;
    if (image?.naturalWidth && image?.naturalHeight) {
      loadedNatural = { w: image.naturalWidth, h: image.naturalHeight };
    }
  }

  async function loadBgFiltered(sha) {
    const seq = ++bgFilterSeq;
    bgFiltered = "";
    bgFilterSha = "";
    try {
      const data = await api("/api/bg-clean", { sha });
      if (seq !== bgFilterSeq || loadedSha !== sha) return;
      if (data.matched && data.image) {
        bgFiltered = data.image;
        bgFilterSha = sha;
      } else {
        bgFilterSha = sha;
      }
    } catch (_) {
      if (seq === bgFilterSeq) bgFilterSha = sha;
    }
  }

  function toggleBgFilter(event) {
    bgFilter = event.target.checked;
    try {
      localStorage.setItem("captcha.bgfilter.v2", bgFilter ? "1" : "0");
    } catch (_) {
      /* 存储不可用 */
    }
    if (!bgFilter) {
      bgFilterSeq += 1;
      bgFiltered = "";
      bgFilterSha = "";
      return;
    }
    if (kind === "click" && entrySha) {
      void loadBgFiltered(entrySha);
    }
  }

  $: shownImage =
    bgFilter && bgFiltered && bgFilterSha === entrySha
      ? bgFiltered
      : entry
        ? imageUrl(entry)
        : "";
  $: if (
    editRequest &&
    editRequest !== lastEditRequest &&
    entry &&
    entry.image_sha256 === editSha
  ) {
    lastEditRequest = editRequest;
    if (!editing) startEdit();
  }
  $: selectedItem = boxes.find((item) => item.id === selectedBox) || null;
  $: promptBoxCount = boxes.filter((item) => item.role === "prompt").length;
  $: targetBoxCount = boxes.filter((item) => item.target_order != null).length;
  $: distractorCount = boxes.filter(
    (item) => item.role !== "prompt" && item.target_order == null,
  ).length;
  $: reviewedBoxCount = boxes.filter((item) => item.reviewed).length;
  $: promptOrderMax = Math.max(
    0,
    ...boxes
      .filter((item) => item.role === "prompt")
      .map((item) => Number(item.order) || 0),
  );
  $: targetOrderMax = Math.max(
    pointCount,
    ...boxes
      .filter((item) => item.target_order != null)
      .map((item) => Number(item.target_order) || 0),
  );
  $: canDeleteSelected = Boolean(selectedItem);
  $: hasPairBoxes = boxes.some(
    (item) => item.role === "prompt" || item.target_order != null,
  );
  $: allBoxesReviewed = boxes.length > 0 && reviewedBoxCount === boxes.length;
  $: canQuickReview =
    kind === "click" &&
    boxes.length > 0 &&
    !allBoxesReviewed &&
    promptBoxCount >= pointCount &&
    targetBoxCount >= pointCount;
  $: shownBoxes = hideReviewed
    ? boxes.filter((item) => !item.reviewed)
    : boxes;
  $: canSaveBoxes =
    boxes.length > 0 &&
    targetBoxCount >= pointCount &&
    promptBoxCount >= pointCount;
  $: boxWarning = !editing
    ? ""
    : targetBoxCount < pointCount
      ? tr("box.warning.target", { have: targetBoxCount, need: pointCount })
      : promptBoxCount < pointCount
        ? tr("box.warning.prompt", { have: promptBoxCount, need: pointCount })
        : "";

  $: meta = entry
    ? [
        `${tr("review.meta.label")}: ${entry.label || ""}`,
        `${tr("review.meta.kind")}: ${kind}`,
        `${tr("review.meta.verified")}: ${entry.verified ? tr("common.yes") : tr("common.no")}`,
        `${tr("review.meta.points")}: ${JSON.stringify(entry.points || [])}`,
        `${tr("review.meta.boxes")}: ${(entry.boxes || []).length} (${entry.boxes_source || tr("gallery.sourceNone")})`,
        `${tr("review.meta.reviewedBoxes")}: ${(entry.boxes || []).filter((b) => b.reviewed).length}/${(entry.boxes || []).length}`,
        `${tr("review.meta.photoStart")}: ${entry.photo_start ?? ""}`,
        `${tr("review.meta.promptChars")}: ${(entry.prompt_chars || []).join("")}`,
        `${tr("review.meta.gateway")}: ${entry.gateway || ""}`,
        `${tr("review.meta.captured")}: ${entry.captured_at || ""}`,
        `${tr("review.meta.source")}: ${entry.source || ""}`,
        `${tr("review.meta.sha")}: ${entry.image_sha256 || ""}`,
      ].join("\n")
    : "";

  function filterLabel(value) {
    const map = {
      all: "review.filter.all",
      verified: "review.filter.verified",
      unverified: "review.filter.unverified",
      "missing-boxes": "review.filter.missingBoxes",
      "auto-boxes": "review.filter.autoBoxes",
      "reviewed-boxes": "review.filter.reviewedBoxes",
      "unreviewed-boxes": "review.filter.unreviewedGlyphs",
    };
    return tr(map[value] || "review.filter.all");
  }

  function makeBox(raw) {
    const normalized = normalizeBox(raw, { origin: raw.origin || "local" });
    return { id: raw.id ?? ++boxSeq, ...(normalized || {}) };
  }

  function loadBoxesFromEntry(item) {
    boxes = (item?.boxes || []).map((box) =>
      makeBox({
        ...box,
        reviewed: Boolean(box.reviewed),
        box: Array.isArray(box.box) ? [...box.box] : [0, 0, 1, 1],
      }),
    );
    points = (item?.points || []).map((point) => [
      Number(point[0]),
      Number(point[1]),
    ]);
    promptChars = (item?.prompt_chars || []).join("");
    photoStart = Number(item?.photo_start || 0);
    selectedBox = null;
    pointDrag = null;
    hideReviewed = false;
    undoStack = [];
    redoStack = [];
  }

  function cloneBoxes(list) {
    return list.map((item) => ({ ...item, box: [...item.box] }));
  }

  function snapshot() {
    return {
      boxes: cloneBoxes(boxes),
      points: points.map((point) => [...point]),
      promptChars,
    };
  }

  function pushHistory() {
    undoStack = [...undoStack.slice(-49), snapshot()];
    redoStack = [];
  }

  function restore(snap) {
    boxes = cloneBoxes(snap.boxes);
    points = snap.points.map((point) => [...point]);
    promptChars = snap.promptChars;
    selectedBox = null;
    drawing = null;
    dragging = null;
    pointDrag = null;
  }

  function undo() {
    if (!editing || !undoStack.length) return;
    const snap = undoStack[undoStack.length - 1];
    undoStack = undoStack.slice(0, -1);
    redoStack = [...redoStack, snapshot()];
    restore(snap);
  }

  function redo() {
    if (!editing || !redoStack.length) return;
    const snap = redoStack[redoStack.length - 1];
    redoStack = redoStack.slice(0, -1);
    undoStack = [...undoStack, snapshot()];
    restore(snap);
  }

  function markAllReviewed() {
    if (!editing || !boxes.length) return;
    pushHistory();
    boxes = boxes.map((item) => ({ ...item, reviewed: true }));
  }

  function applyHideReviewed(value) {
    hideReviewed = value;
    if (hideReviewed && selectedItem && selectedItem.reviewed) {
      selectedBox = null;
    }
  }

  function toggleHideReviewed(event) {
    applyHideReviewed(event.target.checked);
  }

  function cycleBox(direction) {
    if (!editing || !shownBoxes.length) return;
    const current = shownBoxes.findIndex((item) => item.id === selectedBox);
    const next =
      current === -1
        ? direction > 0
          ? 0
          : shownBoxes.length - 1
        : (current + direction + shownBoxes.length) % shownBoxes.length;
    selectedBox = shownBoxes[next].id;
  }

  function nudgeSelected(dx, dy) {
    if (!selectedItem) return;
    pushHistory();
    const [x1, y1, x2, y2] = selectedItem.box;
    updateBox(selectedItem.id, [x1 + dx, y1 + dy, x2 + dx, y2 + dy]);
  }

  function resizeSelected(dx, dy) {
    if (!selectedItem) return;
    pushHistory();
    const [x1, y1, x2, y2] = selectedItem.box;
    updateBox(selectedItem.id, [
      x1,
      y1,
      Math.max(x1 + 2, x2 + dx),
      Math.max(y1 + 2, y2 + dy),
    ]);
  }

  function cycleTargetOrder() {
    if (!selectedItem || selectedItem.role === "prompt") return;
    pushHistory();
    const max = Math.max(pointCount, targetOrderMax, 1);
    const next = nextTargetOrder(selectedItem.target_order, max);
    const nextBox = { ...selectedItem };
    if (next === null) {
      delete nextBox.target_order;
      delete nextBox.angle;
    } else {
      nextBox.target_order = next;
    }
    updateBoxObject(nextBox);
  }

  function cyclePromptOrder() {
    if (!selectedItem || selectedItem.role !== "prompt") return;
    pushHistory();
    const max = Math.max(promptOrderMax, 1);
    const order = nextPromptOrder(selectedItem.order, max);
    updateBoxObject({ ...selectedItem, order });
  }

  function imageUrl(item) {
    return (
      "/api/labeled/image?sha=" +
      encodeURIComponent(item.image_sha256) +
      "&provider=" +
      encodeURIComponent(provider)
    );
  }

  function naturalPoint(event) {
    if (!imgEl || !natural.w || !natural.h) return null;
    const rect = imgEl.getBoundingClientRect();
    if (!rect.width || !rect.height) return null;
    const localX = event.clientX - rect.left;
    const localY = event.clientY - rect.top;
    return {
      x: Math.max(0, Math.min(natural.w - 1,
        Math.round((localX * natural.w) / rect.width))),
      y: Math.max(0, Math.min(natural.h - 1,
        Math.round((localY * natural.h) / rect.height))),
    };
  }

  function updateBox(id, nextBox) {
    boxes = boxes.map((item) =>
      item.id === id
        ? { ...item, box: clampBox(nextBox, natural) }
        : item,
    );
  }

  function updateBoxObject(next) {
    boxes = boxes.map((item) => (item.id === next.id ? next : item));
  }

  function startDrag(event, item) {
    if (!editing || drawBox) return;
    event.stopPropagation();
    event.preventDefault();
    const point = naturalPoint(event);
    if (!point) return;
    const picked = pickOverlapBox(point, item, shownBoxes, selectedBox);
    selectedBox = picked.id;
    dragging = {
      id: picked.id,
      mode: "move",
      start: point,
      orig: [...picked.box],
      historyPushed: false,
    };
    svgEl?.setPointerCapture?.(event.pointerId);
  }

  function startResize(event, item) {
    if (!editing || drawBox) return;
    event.stopPropagation();
    event.preventDefault();
    selectedBox = item.id;
    const point = naturalPoint(event);
    if (!point) return;
    pushHistory();
    dragging = {
      id: item.id,
      mode: "resize",
      start: point,
      orig: [...item.box],
    };
    svgEl?.setPointerCapture?.(event.pointerId);
  }

  function onSvgDown(event) {
    if (!editing) return;
    if (drawBox) {
      const point = naturalPoint(event);
      if (!point) return;
      event.preventDefault();
      drawing = { x1: point.x, y1: point.y, x2: point.x, y2: point.y };
      svgEl?.setPointerCapture?.(event.pointerId);
    } else {
      selectedBox = null;
    }
  }

  function onSvgMove(event) {
    if (!editing) return;
    const point = naturalPoint(event);
    if (!point) return;
    hoverPoint = point;
    if (drawing) {
      drawing = { ...drawing, x2: point.x, y2: point.y };
      return;
    }
    if (!dragging) return;
    if (!dragging.historyPushed) {
      pushHistory();
      dragging = { ...dragging, historyPushed: true };
    }
    const dx = point.x - dragging.start.x;
    const dy = point.y - dragging.start.y;
    const [x1, y1, x2, y2] = dragging.orig;
    if (dragging.mode === "move") {
      updateBox(dragging.id, [x1 + dx, y1 + dy, x2 + dx, y2 + dy]);
    } else {
      updateBox(dragging.id, [x1, y1, x2 + dx, y2 + dy]);
    }
  }

  function onSvgUp(event) {
    if (drawing) {
      const box = clampBox([
        Math.min(drawing.x1, drawing.x2),
        Math.min(drawing.y1, drawing.y2),
        Math.max(drawing.x1, drawing.x2),
        Math.max(drawing.y1, drawing.y2),
      ], natural);
      if (box[2] - box[0] >= 4 && box[3] - box[1] >= 4) {
        pushHistory();
        const item = makeBox({
          role: "glyph",
          box,
          source: "manual",
        });
        boxes = [...boxes, item];
        selectedBox = item.id;
      }
      drawing = null;
      drawBox = false;
    }
    if (dragging) {
      dragging = null;
    }
    if (svgEl?.hasPointerCapture?.(event.pointerId)) {
      svgEl.releasePointerCapture(event.pointerId);
    }
  }

  function deleteSelected() {
    if (!canDeleteSelected) return;
    pushHistory();
    boxes = boxes.filter((item) => item.id !== selectedBox);
    selectedBox = null;
  }

  function toggleReviewed() {
    if (!selectedItem) return;
    pushHistory();
    updateBoxObject({ ...selectedItem, reviewed: !selectedItem.reviewed });
  }

  function toggleRole() {
    if (!selectedItem) return;
    pushHistory();
    if (selectedItem.role === "prompt") {
      const next = { ...selectedItem, role: "glyph" };
      delete next.order;
      delete next.target_order;
      delete next.angle;
      next.source = "manual";
      updateBoxObject(next);
    } else {
      const next = {
        ...selectedItem,
        role: "prompt",
        order: promptOrderMax + 1,
      };
      delete next.target_order;
      delete next.angle;
      updateBoxObject(next);
    }
  }

  function setPromptOrder(event) {
    if (!selectedItem || selectedItem.role !== "prompt") return;
    pushHistory();
    const order = Math.max(1, Number(event.target.value) || 1);
    updateBoxObject({
      ...selectedItem,
      role: "prompt",
      order,
    });
  }

  function setTargetOrder(event) {
    if (!selectedItem || selectedItem.role === "prompt") return;
    pushHistory();
    const value = event.target.value;
    const next = { ...selectedItem };
    if (value === "glyph") {
      delete next.target_order;
      delete next.angle;
    } else {
      next.target_order = Math.max(1, Number(value) || 1);
    }
    updateBoxObject(next);
  }

  function onPromptChars(event) {
    promptChars = event.target.value;
  }

  function startPointDrag(event, index) {
    if (!editing || drawBox) return;
    event.stopPropagation();
    event.preventDefault();
    const point = naturalPoint(event);
    if (!point) return;
    pushHistory();
    const orig = points[index] || [0, 0];
    pointDrag = {
      index,
      offsetX: point.x - orig[0],
      offsetY: point.y - orig[1],
    };
  }

  function onWindowMove(event) {
    if (!pointDrag) return;
    const point = naturalPoint(event);
    if (!point) return;
    const x = Math.max(0, Math.min(natural.w - 1,
      Math.round(point.x - pointDrag.offsetX)));
    const y = Math.max(0, Math.min(natural.h - 1,
      Math.round(point.y - pointDrag.offsetY)));
    points = points.map((item, index) =>
      index === pointDrag.index ? [x, y] : item,
    );
    boxes = applyTargetAssignments(boxes, points);
  }

  function onWindowUp() {
    if (pointDrag) {
      const index = pointDrag.index;
      pointDrag = null;
      // 松开时再按最终坐标重算一次，确保悬停边界也正确切换目标框。
      if (editing && points.length) {
        boxes = applyTargetAssignments(boxes, points);
        const order = index + 1;
        const matched = boxes.find(
          (item) =>
            item.role === "glyph" && Number(item.target_order) === order,
        );
        if (matched) selectedBox = matched.id;
      }
    }
  }

  function startEdit() {
    loadBoxesFromEntry(entry);
    editing = true;
    drawBox = false;
    drawing = null;
    dragging = null;
    const firstUnreviewed = boxes.find((item) => !item.reviewed);
    selectedBox = (firstUnreviewed || boxes[0])?.id ?? null;
    // 首轮保存可能没有框提议；进入编辑时按当前点自动补一轮，避免空编辑页和缺失配对预览。
    if (
      kind === "click" &&
      points.length &&
      !boxes.some(
        (item) => item.role === "prompt" || item.target_order != null,
      )
    ) {
      void redetectBoxes();
    }
  }

  function cancelEdit() {
    editing = false;
    saving = false;
    drawBox = false;
    drawing = null;
    dragging = null;
    selectedBox = null;
    loadBoxesFromEntry(entry);
  }

  async function redetectBoxes() {
    if (!entry || redetecting) return;
    const sha = entry.image_sha256;
    redetecting = true;
    try {
      const data = await api("/api/labeled/detect-boxes", {
        sha,
        points: points.map((point) => [
          Math.round(point[0]),
          Math.round(point[1]),
        ]),
      });
      // 请求期间切换了样本或取消了编辑，丢弃旧响应。
      if (!editing || loadedSha !== sha) return;
      pushHistory();
      const fresh = [];
      for (const item of data.prompt_boxes || []) {
        fresh.push(
          makeBox({
            role: "prompt",
            order: item.order,
            box: item.box,
            source: "caption",
            origin: "local",
          }),
        );
      }
      for (const item of data.target_boxes || []) {
        fresh.push(
          makeBox({
            role: "glyph",
            target_order: item.order,
            box: item.box,
            angle: item.angle,
            source: item.source || "yolo",
            origin: "proposal",
          }),
        );
      }
      for (const item of data.glyph_boxes || []) {
        fresh.push(
          makeBox({
            role: "glyph",
            box: item.box,
            source: item.source || "detector",
            origin: "local",
          }),
        );
      }
      if (!fresh.length) {
        pushToast(tr("box.redetectEmpty"), "info");
        return;
      }
      boxes = fresh;
      selectedBox = null;
      drawing = null;
      dragging = null;
      pushToast(tr("box.redetectDone", { count: boxes.length }), "ok");
    } catch (error) {
      pushToast(
        tr("toast.actionFailed", { error: String(error.message || error) }),
        "error",
        5000,
      );
    } finally {
      redetecting = false;
    }
  }

  async function saveBoxes() {
    if (!entry || !canSaveBoxes || saving) return;
    saving = true;
    const payload = serializeBoxes(boxes);
    const result = await onSaveBoxes(
      entry.image_sha256,
      payload,
      promptChars,
      photoStart,
      points.map((point) => [Math.round(point[0]), Math.round(point[1])]),
    );
    saving = false;
    if (result) {
      editing = false;
      drawBox = false;
      drawing = null;
      dragging = null;
      selectedBox = null;
      if (typeof result === "object") {
        loadBoxesFromEntry(result);
      }
    }
  }

  async function quickMarkReviewed(advance = true) {
    if (!entry || !canQuickReview || quickSaving) return;
    quickSaving = true;
    const reviewedBoxes = (entry.boxes || []).map((box) => ({
      ...box,
      reviewed: true,
    }));
    const result = await onSaveBoxes(
      entry.image_sha256,
      reviewedBoxes,
      (entry.prompt_chars || []).join(""),
      Number(entry.photo_start || 0),
      entry.points || [],
    );
    quickSaving = false;
    if (!result) return;
    if (advance) {
      // R 快速复核后直接跳到下一个未复核样本；Shift+R 只标记当前样本。
      onNextUnreviewed();
      return;
    }
    if (typeof result === "object") {
      loadBoxesFromEntry(result);
    } else {
      boxes = boxes.map((item) => ({ ...item, reviewed: true }));
    }
  }

  async function copyLink() {
    try {
      await navigator.clipboard.writeText(window.location.href);
    } catch (_) {
      window.prompt(tr("review.copyPrompt"), window.location.href);
    }
    copiedLink = true;
    setTimeout(() => {
      copiedLink = false;
    }, 1500);
  }

  function handleBoxKey(event) {
    if (!entry) return;
    const key = event.key.toLowerCase();
    const mod = event.metaKey || event.ctrlKey;
    if (!editing) {
      if (
        !mod &&
        !["INPUT", "TEXTAREA", "SELECT"].includes(event.target.tagName) &&
        kind === "click"
      ) {
        if (key === "r") {
          event.preventDefault();
          void quickMarkReviewed(!event.shiftKey);
        } else if (key === "e") {
          event.preventDefault();
          startEdit();
        } else if (key === "u") {
          event.preventDefault();
          onNextUnreviewed();
        }
      }
      return;
    }
    if (mod && key === "z") {
      event.preventDefault();
      if (event.shiftKey) redo();
      else undo();
      return;
    }
    if (mod && key === "y") {
      event.preventDefault();
      redo();
      return;
    }
    if (mod && (key === "s" || event.key === "Enter")) {
      event.preventDefault();
      void saveBoxes();
      return;
    }
    if (event.altKey) return;
    if (["INPUT", "TEXTAREA", "SELECT"].includes(event.target.tagName)) return;
    if (event.key === "Tab" && shownBoxes.length) {
      event.preventDefault();
      cycleBox(event.shiftKey ? -1 : 1);
      return;
    }
    const arrows = {
      ArrowLeft: [-1, 0],
      ArrowRight: [1, 0],
      ArrowUp: [0, -1],
      ArrowDown: [0, 1],
    };
    if (arrows[event.key]) {
      if (mod) {
        if (!selectedItem) return;
        event.preventDefault();
        const [dx, dy] = arrows[event.key];
        const step = event.shiftKey ? 5 : 1;
        resizeSelected(dx * step, dy * step);
        return;
      }
      if (selectedItem) {
        event.preventDefault();
        const [dx, dy] = arrows[event.key];
        const step = event.shiftKey ? 5 : 1;
        nudgeSelected(dx * step, dy * step);
      }
      return;
    }
    if (mod) return;
    if (key === "d") {
      event.preventDefault();
      void redetectBoxes();
      return;
    }
    if (
      (event.key === "Delete" || event.key === "Backspace") &&
      canDeleteSelected
    ) {
      event.preventDefault();
      deleteSelected();
    } else if (event.key === "Escape") {
      selectedBox = null;
      drawing = null;
      drawBox = false;
    } else if (key === "n") {
      drawBox = !drawBox;
      drawing = null;
      if (drawBox) selectedBox = null;
    } else if (key === "p") {
      toggleRole();
    } else if (key === "r") {
      toggleReviewed();
    } else if (key === "t") {
      cycleTargetOrder();
    } else if (key === "o") {
      cyclePromptOrder();
    } else if (key === "a") {
      markAllReviewed();
    } else if (key === "h") {
      applyHideReviewed(!hideReviewed);
    }
  }
</script>

<svelte:window
  on:keydown={handleBoxKey}
  on:pointermove={onWindowMove}
  on:pointerup={onWindowUp}
/>

<p class="hint">
  {tr("review.hint")}
  {#if entry?.verified}{tr("review.verifiedHint")}{/if}
</p>
<p class="msg">{message}</p>
<div class="toolbar">
  <select
    id="review-filter"
    name="review-filter"
    value={filter}
    disabled={editing}
    on:change={(event) => onFilter(event.target.value)}
  >
    <option value="all">{tr("review.filter.all")} ({filterCounts.all ?? 0})</option>
    {#if mode === "click"}
      <option value="missing-boxes">{tr("review.filter.missingBoxes")} ({filterCounts["missing-boxes"] ?? 0})</option>
      <option value="unreviewed-boxes">{tr("review.filter.unreviewedGlyphs")} ({filterCounts["unreviewed-boxes"] ?? 0})</option>
    {:else}
      <option value="verified">{tr("review.filter.verified")} ({filterCounts.verified ?? 0})</option>
      <option value="unverified">{tr("review.filter.unverified")} ({filterCounts.unverified ?? 0})</option>
    {/if}
  </select>
  <span class="status">{tr("review.shown", { count: entries.length })}</span>
  {#if entry}
    <button
      class="secondary"
      on:click={copyLink}
      title={tr("review.copyTitle")}
    >{copiedLink ? tr("review.linkCopied") : tr("review.copyLink")}</button>
  {/if}
  {#if mode === "click" && entry}
    <label class="hint" title={tr("label.bgFilterTitle")}>
      <input
        id="review-bg-filter"
        name="review-bg-filter"
        type="checkbox"
        checked={bgFilter}
        on:change={toggleBgFilter}
      />
      {tr("label.bgFilter")}
    </label>
  {/if}
  {#if kind === "click" && entry && !editing}
    <button class="secondary" on:click={startEdit}>{tr("review.editPointsBoxes")}</button>
    <button class="secondary" on:click={onNextUnreviewed}>{tr("review.nextUnreviewed")}</button>
  {/if}
</div>
{#if !entries.length}
  <p class="empty">
    {filter === "all" ? tr("review.emptyAll") : tr("review.emptyFilter", { filter: filterLabel(filter) })}
  </p>
{:else if entry}
  {#if editing}
    <div class="mode-banner" class:draw={drawBox}>
      <strong>{drawBox ? tr("box.banner.draw") : tr("box.banner.editReview")}</strong>
      <span>
        {drawBox ? tr("box.banner.drawHint") : tr("box.banner.editReviewHint")}
      </span>
    </div>
  {:else if kind === "click" && points.length && !hasPairBoxes}
    <p class="hint warn">{tr("review.noBoxesHint")}</p>
  {/if}
  <div class="editor-layout">
    <div class="editor-main">
  <div
    class="stage review"
    class:bg-clean={kind === "click" && bgFilter}
    class:box-editing={editing}
    class:box-drawing={editing && drawBox}
  >
    <img bind:this={imgEl} src={shownImage} alt={tr("review.imageAlt")} draggable="false"
         on:load={onImageLoad}
         style={`width:min(${Math.min(natural.w * 2, 860)}px, max(260px, calc((100vh - 265px) * ${(natural.w / Math.max(1, natural.h)).toFixed(4)})))`} />
    <svg
      bind:this={svgEl}
      class="box-layer"
      class:edit={editing}
      class:draw={editing && drawBox}
      viewBox={`0 0 ${natural.w} ${natural.h}`}
      preserveAspectRatio="none"
      on:pointerdown={onSvgDown}
      on:pointermove={onSvgMove}
      on:pointerup={onSvgUp}
      on:pointerleave={() => (hoverPoint = null)}
    >
      {#each shownBoxes as box (box.id)}
        <rect
          class="box-rect"
          class:prompt={box.role === "prompt"}
          class:target={box.target_order != null}
          class:glyph={box.role === "glyph" && box.target_order == null}
          class:reviewed={box.reviewed}
          class:selected={editing && selectedBox === box.id}
          x={box.box[0]}
          y={box.box[1]}
          width={box.box[2] - box.box[0] + 1}
          height={box.box[3] - box.box[1] + 1}
          on:pointerdown={(event) => startDrag(event, box)}
        />
        <text class="box-label" x={box.box[0] + 2} y={box.box[1] + 9}>
          {boxLabel(box)}{box.reviewed ? " ✓" : ""}
        </text>
        {#if editing && selectedBox === box.id}
          <rect
            class="box-handle"
            x={box.box[2] - 4}
            y={box.box[3] - 4}
            width="8"
            height="8"
            on:pointerdown={(event) => startResize(event, box)}
          />
        {/if}
      {/each}
      {#if drawing}
        <rect
          class="box-drawing"
          x={Math.min(drawing.x1, drawing.x2)}
          y={Math.min(drawing.y1, drawing.y2)}
          width={Math.abs(drawing.x2 - drawing.x1)}
          height={Math.abs(drawing.y2 - drawing.y1)}
        />
      {/if}
    </svg>
    {#each points as point, i}
      <span
        class="marker review"
        class:editable={editing && !drawBox}
        class:dragging={pointDrag && pointDrag.index === i}
        title={editing ? tr("review.dragPoint", { n: i + 1 }) : undefined}
        on:pointerdown={(event) => startPointDrag(event, i)}
        style={`left:${(point[0] / natural.w) * 100}%;top:${(point[1] / natural.h) * 100}%`}
      >
        {i + 1}
      </span>
    {/each}
    {#if prediction && prediction.coordinates && !editing}
      {#each prediction.coordinates as point, i}
        <span class="marker predicted"
              title={`${tr("review.errorPx", { value: prediction.errors?.[i] ?? "?" })}${
                prediction.point_confidences?.[i] != null
                  ? ` · ${Math.round(Number(prediction.point_confidences[i]) * 100)}%`
                  : ""
              }`}
              style={`left:${(point[0] / natural.w) * 100}%;top:${(point[1] / natural.h) * 100}%`}>
          {i + 1}
        </span>
      {/each}
    {/if}
  </div>
  {#if kind === "click" && boxes.length}
    <PairPreviews
      {boxes}
      image={shownImage}
      {natural}
      chars={promptChars}
    />
  {/if}
    </div>
    <aside class="editor-side">
  {#if editing}
    <div class="action-dock">
      <OverlapStack
        items={overlapStack}
        {selectedBox}
        onSelect={(id) => (selectedBox = id)}
      />
      {#if boxWarning}
        <p class="hint warn dock-line">{boxWarning}</p>
      {/if}
      <details class="shortcut-help">
        <summary>{tr("box.shortcutsSummary")}</summary>
        <p class="dock-hint">
          {tr("box.helpReview")}
        </p>
      </details>
      <div class="toolbar">
        <button
          class="secondary"
          on:click={undo}
          disabled={!undoStack.length}
          title={tr("box.undoEditTitle")}
        >{tr("box.undoReview")}</button>
        <button
          class="secondary"
          on:click={redo}
          disabled={!redoStack.length}
          title={tr("box.redoTitle")}
        >{tr("box.redoReview")}</button>
        <button
          class="secondary mode-toggle"
          class:active={drawBox}
          title={drawBox ? tr("box.cancelDrawTitle") : tr("box.drawTitle")}
          on:click={() => {
            drawBox = !drawBox;
            drawing = null;
            if (drawBox) selectedBox = null;
          }}
        >
          {drawBox ? tr("box.drawing") : tr("box.drawGlyph")}
        </button>
        <button
          class="secondary danger-outline"
          title={tr("box.removeBoxTitle")}
          on:click={deleteSelected}
          disabled={!canDeleteSelected}
        >
          {tr("box.removeBox")}
        </button>
        <button
          class="secondary reviewed-toggle"
          class:active={selectedItem?.reviewed}
          title={tr("box.markReviewedTitle")}
          on:click={toggleReviewed}
          disabled={!selectedItem}
        >
          {selectedItem?.reviewed ? tr("box.reviewed") : tr("box.markReviewed")}
        </button>
        <button
          class="secondary"
          on:click={markAllReviewed}
          disabled={!boxes.length || reviewedBoxCount === boxes.length}
          title={tr("box.markAllTitleReview")}
        >{tr("box.markAllReviewed")}</button>
        <label class="hint">
          <input
            type="checkbox"
            checked={hideReviewed}
            on:change={toggleHideReviewed}
          />
          {tr("box.hideReviewed")}
        </label>
        <button
          class="secondary"
          title={tr("box.switchRoleTitle")}
          on:click={toggleRole}
          disabled={!selectedItem}
        >
          {tr("box.promptGlyph")}
        </button>
        {#if selectedItem}
          <span class="tag selected-tag">
            {selectedItem.reviewed
              ? tr("box.selectedReviewed", { label: boxLabel(selectedItem) })
              : tr("box.selectedUnreviewed", { label: boxLabel(selectedItem) })}
          </span>
          {#if selectedItem.role === "prompt"}
            <label class="hint">
              {tr("box.promptHash")}
              <select value={selectedItem.order ?? 1} on:change={setPromptOrder}>
                {#each Array(Math.max(promptOrderMax, 3)).fill(0) as _, i}
                  <option value={i + 1}>{i + 1}</option>
                {/each}
              </select>
            </label>
          {:else}
            <label class="hint">
              {tr("box.role")}
              <select
                value={selectedItem.target_order ?? "glyph"}
                on:change={setTargetOrder}
              >
                <option value="glyph">{tr("box.glyphDistractor")}</option>
                {#each Array(Math.max(targetOrderMax, 3)).fill(0) as _, i}
                  <option value={i + 1}>{tr("box.targetN", { n: i + 1 })}</option>
                {/each}
              </select>
            </label>
          {/if}
        {/if}
        <label class="hint">
          {tr("box.promptChars")}
          <input
            type="text"
            value={promptChars}
            on:input={onPromptChars}
            placeholder={tr("box.optional")}
            style="width:100px"
          />
        </label>
        <button
          class="secondary"
          on:click={redetectBoxes}
          disabled={redetecting || saving}
          title={tr("box.redetectTitle")}
        >
          {redetecting ? tr("box.redetecting") : tr("box.redetect")}
        </button>
        <button
          class="primary"
          on:click={saveBoxes}
          disabled={!canSaveBoxes || saving}
        >
          {saving ? tr("common.saving") : tr("review.saveBoxes")}
        </button>
        <button class="secondary" on:click={cancelEdit} disabled={saving}>
          {tr("common.cancel")}
        </button>
        <span class="status">
          {tr("box.counts", {
            prompt: promptBoxCount,
            target: targetBoxCount,
            points: pointCount,
            glyph: distractorCount,
            reviewed: reviewedBoxCount,
            total: boxes.length,
          })}
        </span>
      </div>
    </div>
  {:else}
    <pre class="meta">{meta}</pre>
    {#if predictionLoading}
      <p class="hint">{tr("review.runningModel")}</p>
    {:else if predictionError}
      <p class="msg">{tr("review.predictionError", { error: predictionError })}</p>
    {:else if prediction && prediction.text !== undefined}
      <p class="hint">
        {tr("review.modelLine", {
          text: prediction.text || tr("history.empty"),
          result: prediction.exact
            ? tr("review.matchesLabel")
            : tr("review.editsFromLabel", { distance: prediction.distance }),
        })}
        {#if prediction.confidence !== undefined}
          {tr("review.confidence", {
            confidence: prediction.confidence,
            margin: prediction.margin,
          })}
        {/if}
      </p>
    {:else if prediction}
      <p class="hint">
        {tr("review.solverLine", {
          model: prediction.model || "model",
          confidence: prediction.confidence,
          result: prediction.exact ? tr("review.accepted") : tr("review.miss"),
          tolerance: prediction.tolerance,
          errors: (prediction.errors || []).join(", "),
        })}
      </p>
    {/if}
    <div class="action-dock">
      <div class="toolbar">
        <button class="secondary" on:click={onPrev} disabled={index === 0}>{tr("review.prev")}</button>
        <button class="secondary" on:click={onNext} disabled={index >= entries.length - 1}>{tr("review.next")}</button>
        {#if kind === "click"}
          <button
            class="secondary reviewed-toggle"
            class:active={allBoxesReviewed}
            title={canQuickReview
              ? tr("review.markReviewedQuickTitle")
              : allBoxesReviewed
                ? tr("review.allReviewedTitle")
                : tr("gallery.fixFirstTitle")}
            on:click={() => quickMarkReviewed(true)}
            disabled={!canQuickReview || quickSaving}
          >
            {quickSaving
              ? tr("common.saving")
              : allBoxesReviewed
                ? tr("review.reviewedQuick")
                : tr("review.markReviewedQuick")}
          </button>
        {/if}
        <span class="status">{index + 1} / {entries.length}</span>
        {#if kind === "text" && prediction?.text && !prediction.exact}
          <button
            class="secondary"
            on:click={() => onCorrect(prediction.text)}
            disabled={entry.verified || busyAction === "correct"}
            title={entry.verified
              ? tr("review.verifiedLockedTitle")
              : tr("review.replaceLabelTitle")}
          >
            {tr("review.useModelAnswer")}
          </button>
        {/if}
        <button
          class="secondary"
          on:click={onRelabel}
          disabled={Boolean(busyAction)}
          title={tr("review.moveBackTitle")}
        >{tr("review.moveBackQueue")}</button>
        <button class="danger" on:click={onDelete} disabled={Boolean(busyAction)}>{tr("review.delete")}</button>
      </div>
    </div>
  {/if}
    </aside>
  </div>
{/if}
