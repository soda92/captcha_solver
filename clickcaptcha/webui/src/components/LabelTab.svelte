<script>
  import { onDestroy, onMount } from "svelte";

  import HistoryPanel from "./HistoryPanel.svelte";
  import OverlapStack from "./OverlapStack.svelte";
  import PairPreviews from "./PairPreviews.svelte";
  import PredictionBox from "./PredictionBox.svelte";
  import QueueView from "./QueueView.svelte";
  import VerifySection from "./VerifySection.svelte";
  import { api } from "../lib/api.ts";
  import {
    boxLabel,
    boxesAtPoint,
    clampBox,
    demoteTargetBoxes,
    detectPointConflicts,
    nextPromptOrder,
    nextTargetOrder,
    pickOverlapBox,
    planTargetAssignments,
  } from "../lib/boxInteraction.ts";
  import { t as i18nT } from "../lib/i18n.ts";
  import {
    normalizeBox,
    normalizeProposalTarget,
    pointConfidenceLevel,
    suggestionFromDetect,
  } from "../lib/models.ts";
  import { clampPoint } from "../lib/pointEditing.ts";
  import { pushToast } from "../lib/toasts.ts";

  export let mode = "click";
  export let provider = "";
  export let historyVersion = 0;
  export let current = null;
  export let natural = { w: 0, h: 0 };
  export let points = [];
  export let hint = "";
  export let message = "";
  export let prefetch = 0;
  export let queue = 0;
  export let modelAccuracy = null;
  export let verifyEnabled = false;
  export let paused = false;
  export let saving = false;
  export let onToggleFetch = () => {};

  export let selectedPoint = null;
  export let onAddPoint = () => {};
  export let onSelectPoint = () => {};
  export let onMovePoint = () => {};
  export let onSetPoints = () => {};
  export let onSuggestionChange = () => {};
  export let onRemovePoint = () => {};
  export let onUndo = () => {};
  export let onClear = () => {};
  export let onSave = () => {};
  export let onSkip = () => {};
  export let onTextSave = () => {};
  export let onBoxesChange = () => {};
  export let onBoxEditChange = () => {};
  export let onQueueChanged = async () => {};
  export let onTextViewChange = () => {};

  let imgEl = null;
  let verifyRef = null;
  let verifyChecked = storedVerify();
  let textView = storedTextView();
  let currentName = "";
  const MAG = 3;
  const LENS = 150;
  let magnifier = storedMagnifier();
  let bgFilter = storedBgFilter();
  let bgFiltered = "";
  let bgFilterName = "";
  let bgFilterSeq = 0;
  let lens = { visible: false, left: 0, top: 0, bgX: 0, bgY: 0, w: 0, h: 0 };
  let boxes = [];
  let boxSeq = 0;
  let selectedBox = null;
  let editBoxes = false;
  let drawBox = false;
  let drawing = null;
  let dragging = null;
  let promptChars = "";
  let photoStart = 0;
  let svgEl = null;
  let pointsKey = "";
  let proposalSeq = 0;
  let pointDrag = null;
  let hoverPoint = null;
  let detectorModels = [];
  let selectedModel = "";
  let activeModel = "";
  let detecting = false;
  let lastSuggestion = null;
  let pointAlternativePosition = [0, 0, 0];
  $: tr = $i18nT;
  $: overlapStack =
    editBoxes && hoverPoint
      ? [...boxesAtPoint(hoverPoint, boxes)].reverse()
      : [];
  $: selectedItem = boxes.find((item) => item.id === selectedBox) || null;
  $: onBoxEditChange(editBoxes);
  $: onTextViewChange(mode === "text" && textView === "queue");
  onDestroy(() => {
    onBoxEditChange(false);
    onTextViewChange(false);
  });
  onMount(() => {
    void loadDetectorModels();
  });

  async function loadDetectorModels() {
    try {
      const data = await api("/api/propose/models");
      detectorModels = data.models || [];
      if (!detectorModels.some((model) => model.id === selectedModel)) {
        const fallback =
          detectorModels.find((model) => model.default) || detectorModels[0];
        selectedModel = fallback ? fallback.id : "";
      }
    } catch (_) {
      detectorModels = [];
    }
  }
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
    points.length,
    ...boxes
      .filter((item) => item.target_order != null)
      .map((item) => Number(item.target_order) || 0),
  );
  $: boxWarning =
    editBoxes && current
      ? targetBoxCount < points.length
        ? tr("box.warning.target", { have: targetBoxCount, need: points.length })
        : promptBoxCount < points.length
          ? tr("box.warning.prompt", { have: promptBoxCount, need: points.length })
          : ""
      : "";
  $: canDeleteSelected = Boolean(selectedItem);

  function storedVerify() {
    try {
      return localStorage.getItem("captcha.verify") === "1";
    } catch (_) {
      return false;
    }
  }

  function setVerifyChecked(value) {
    verifyChecked = Boolean(value);
    try {
      localStorage.setItem("captcha.verify", verifyChecked ? "1" : "0");
    } catch (_) {
      /* 存储不可用 */
    }
  }

  function storedTextView() {
    try {
      return localStorage.getItem("captcha.labeler.textview") === "queue"
        ? "queue"
        : "single";
    } catch (_) {
      return "single";
    }
  }

  function setTextView(value) {
    textView = value === "queue" ? "queue" : "single";
    try {
      localStorage.setItem("captcha.labeler.textview", textView);
    } catch (_) {
      /* 存储不可用 */
    }
  }

  function storedMagnifier() {
    try {
      return localStorage.getItem("captcha.magnifier") !== "0";
    } catch (_) {
      return true;
    }
  }

  function toggleMagnifier(event) {
    magnifier = event.target.checked;
    try {
      localStorage.setItem("captcha.magnifier", magnifier ? "1" : "0");
    } catch (_) {
      /* 存储不可用 */
    }
  }

  function storedBgFilter() {
    try {
      return localStorage.getItem("captcha.bgfilter.v2") !== "0";
    } catch (_) {
      return true;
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
      bgFilterName = "";
      return;
    }
    if (current && mode === "click") {
      void loadBgFiltered(current.name);
    }
  }

  async function loadBgFiltered(name) {
    const seq = ++bgFilterSeq;
    bgFiltered = "";
    bgFilterName = "";
    try {
      const data = await api("/api/bg-clean", { name });
      if (seq !== bgFilterSeq || !current || current.name !== name) return;
      if (data.matched && data.image) {
        bgFiltered = data.image;
        bgFilterName = name;
      } else {
        bgFiltered = "";
        bgFilterName = name;
        pushToast(tr("label.bgFilterNoMatch"), "info");
      }
    } catch (_) {
      if (seq === bgFilterSeq) {
        bgFiltered = "";
        bgFilterName = name;
      }
    }
  }

  $: displayImage =
    mode === "click" && bgFilter && bgFiltered
      ? bgFiltered
      : current
        ? current.image
        : "";
  $: canVerify = verifyEnabled && Boolean(current && current.verifiable);
  $: if (current && current.name !== currentName) {
    currentName = current.name;
    if (mode === "click") {
      boxes = [];
      selectedBox = null;
      editBoxes = false;
      drawBox = false;
      drawing = null;
      dragging = null;
      promptChars = "";
      photoStart = 0;
      activeModel = "";
      detecting = false;
      lastSuggestion = null;
      pointAlternativePosition = [0, 0, 0];
      onSuggestionChange(null);
      bgFiltered = "";
      bgFilterName = "";
      bgFilterSeq += 1;
      pointsKey = points.map((point) => point.join(",")).join(";");
      lens = { ...lens, visible: false };
      if (bgFilter) void loadBgFiltered(current.name);
      void loadProposals(points.length > 0);
    }
  }

  $: if (mode === "click" && current && current.name === currentName) {
    const key = points.map((point) => point.join(",")).join(";");
    if (key !== pointsKey) {
      pointsKey = key;
      if (!pointDrag) {
        if (points.length) {
          void loadProposals(true);
        } else {
          proposalSeq += 1;
          boxes = demoteTargetBoxes(boxes);
          syncBoxes();
        }
      }
    }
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
      localX,
      localY,
    };
  }

  function handleClick(event) {
    if (mode !== "click" || editBoxes || points.length >= 3) return;
    const point = naturalPoint(event);
    if (point) onAddPoint([point.x, point.y]);
  }

  function handleMove(event) {
    if (mode !== "click" || !magnifier || editBoxes) return;
    const point = naturalPoint(event);
    if (!point) return;
    const rect = imgEl.getBoundingClientRect();
    let left = point.localX - LENS / 2;
    let top = point.localY - LENS - 18;
    if (top < 0) top = point.localY + 18;
    left = Math.max(2, Math.min(left, rect.width - LENS - 2));
    top = Math.max(2, Math.min(top, rect.height - LENS - 2));
    lens = {
      visible: true,
      left,
      top,
      bgX: -(point.x * MAG - LENS / 2),
      bgY: -(point.y * MAG - LENS / 2),
      w: natural.w * MAG,
      h: natural.h * MAG,
    };
  }

  function handleLeave() {
    lens = { ...lens, visible: false };
  }

  function makeBox(raw) {
    const normalized = normalizeBox(raw, { origin: raw.origin || "local" });
    return { id: raw.id ?? ++boxSeq, ...(normalized || {}) };
  }

  function syncBoxes() {
    onBoxesChange(boxes, promptChars, photoStart);
  }

  function baseProposalBoxes(data) {
    return [
      ...(data.prompt_boxes || []).map((item) =>
        makeBox({
          role: "prompt",
          order: item.order,
          box: item.box,
          source: "caption",
          origin: "local",
        }),
      ),
      ...(data.glyph_boxes || []).map((item) =>
        makeBox({
          role: "glyph",
          box: item.box,
          source: item.source || "detector",
          origin: "local",
        }),
      ),
    ];
  }

  function applyProposal(data, withPoints, replace, pointList = points) {
    if (!photoStart) {
      photoStart = Number(data.photo_start || 0);
    }
    if (!withPoints) {
      boxes = baseProposalBoxes(data);
      selectedBox = null;
      syncBoxes();
      return;
    }
    const fresh = replace || !boxes.some((item) => item.role === "prompt");
    const incoming = fresh ? baseProposalBoxes(data) : boxes;
    const prompts = incoming.filter((item) => item.role === "prompt");
    // origin==="local" 的 glyph 框（手动绘制/检测器）跨提议刷新保留；
    // 旧的 proposal target 也先降级为本地字形框候选，这样移动点击点后
    // 旧目标框仍保留为干扰项（或重新分配为新目标），不会凭空消失。
    const existingLocals = incoming.filter(
      (item) => item.role === "glyph" && item.origin !== "proposal",
    );
    const demotedTargets = demoteTargetBoxes(
      incoming.filter(
        (item) => item.role === "glyph" && item.origin === "proposal",
      ),
    ).filter(
      (item) =>
        !existingLocals.some(
          (local) =>
            local.box[0] === item.box[0] &&
            local.box[1] === item.box[1] &&
            local.box[2] === item.box[2] &&
            local.box[3] === item.box[3],
        ),
    );
    const localBoxes = [...existingLocals, ...demotedTargets];
    const serverTargets = (data.target_boxes || [])
      .map(normalizeProposalTarget)
      .filter(Boolean);
    const plan = planTargetAssignments(pointList, localBoxes, serverTargets);
    const localAssignments = new Map();
    const newTargets = [];
    for (const assignment of plan) {
      if (assignment.localId != null) {
        localAssignments.set(assignment.localId, assignment);
      } else if (assignment.serverTarget) {
        newTargets.push(
          makeBox({
            role: "glyph",
            target_order: assignment.order,
            box: assignment.serverTarget.box,
            angle: assignment.serverTarget.angle,
            source: assignment.serverTarget.source || "match",
            origin: "proposal",
          }),
        );
      }
    }
    const updatedLocals = localBoxes.map((item) => {
      const assignment = localAssignments.get(item.id);
      if (assignment) {
        const next = { ...item, target_order: assignment.order };
        const angle = assignment.serverTarget?.angle ?? item.angle;
        if (angle != null) next.angle = angle;
        return next;
      }
      if (item.target_order != null) {
        const next = { ...item };
        delete next.target_order;
        return next;
      }
      return item;
    });
    boxes = [...prompts, ...updatedLocals, ...newTargets];
    syncBoxes();
  }

  async function loadProposals(withPoints = false, model = activeModel, replace = false) {
    if (!current || mode !== "click") return;
    const name = current.name;
    const seq = ++proposalSeq;
    const payload = { name };
    if (model) payload.model = model;
    if (withPoints && points.length) payload.points = points;
    try {
      const data = await api("/api/propose", payload);
      if (!current || current.name !== name || seq !== proposalSeq) return;
      applyProposal(data, withPoints, replace);
    } catch (_) {
      /* 框提议为尽力而为 */
    }
  }

  async function detectWithModel() {
    if (!current || mode !== "click" || detecting) return;
    const name = current.name;
    const seq = ++proposalSeq;
    activeModel = selectedModel;
    detecting = true;
    try {
      const data = await api("/api/detect", { name, model: activeModel });
      if (!current || current.name !== name || seq !== proposalSeq) return;
      const nextPoints = (data.points || [])
        .map((point) => [Number(point[0]), Number(point[1])])
        .filter(
          (point) =>
            Number.isFinite(point[0]) &&
            Number.isFinite(point[1]) &&
            point[0] >= 0 &&
            point[1] >= 0 &&
            point[0] < natural.w &&
            point[1] < natural.h,
        );
      if (!nextPoints.length) {
        throw new Error(tr("label.detectNoPoints"));
      }
      pointsKey = nextPoints.map((point) => point.join(",")).join(";");
      onSetPoints(nextPoints);
      applyProposal(data.proposal || {}, true, true, nextPoints);
      const suggestion = suggestionFromDetect(data, activeModel);
      lastSuggestion = suggestion;
      pointAlternativePosition = [0, 0, 0];
      onSuggestionChange(suggestion);
      pushToast(
        tr("label.detectedPoints", {
          count: nextPoints.length,
          confidence: Number(data.confidence ?? 0).toFixed(2),
        }),
        "ok",
      );
    } catch (error) {
      pushToast(
        tr("toast.actionFailed", { error: String(error.message || error) }),
        "error",
        5000,
      );
    } finally {
      detecting = false;
    }
  }

  function resetBoxes() {
    proposalSeq += 1;
    detecting = false;
    boxes = [];
    selectedBox = null;
    drawBox = false;
    drawing = null;
    dragging = null;
    activeModel = "";
    photoStart = 0;
    promptChars = "";
    pointsKey = "";
    lastSuggestion = null;
    pointAlternativePosition = [0, 0, 0];
    onSuggestionChange(null);
    onSetPoints([]);
    syncBoxes();
  }

  function pct(value) {
    if (value === null || value === undefined) return "—";
    return `${(Number(value) * 100).toFixed(1)}%`;
  }

  function pointConfidence(index) {
    const values = lastSuggestion?.point_confidences;
    if (!Array.isArray(values) || index >= values.length) return null;
    const value = Number(values[index]);
    return Number.isFinite(value) ? value : null;
  }

  function pointMargin(index) {
    const values = lastSuggestion?.point_margins;
    if (!Array.isArray(values) || index >= values.length) return null;
    const value = Number(values[index]);
    return Number.isFinite(value) ? value : null;
  }

  function pointHasConflict(index) {
    return (lastSuggestion?.conflicts || []).some((conflict) =>
      (conflict.points || []).includes(index + 1),
    );
  }

  function pointConfidenceClass(index) {
    const confidence = pointConfidence(index);
    if (confidence == null) return "";
    return pointConfidenceLevel(
      confidence,
      pointMargin(index),
      pointHasConflict(index),
    );
  }

  function pointMarkerTitle(index) {
    let title =
      mode === "click"
        ? tr("label.pointTitle", { n: index + 1 })
        : "";
    const confidence = pointConfidence(index);
    if (confidence != null) {
      title += ` · ${Math.round(confidence * 100)}%`;
      const margin = pointMargin(index);
      if (margin != null) title += ` · Δ${Math.round(margin * 100)}%`;
    }
    return title || undefined;
  }

  function pointCandidates(index) {
    return lastSuggestion?.top_candidates?.[index] || [];
  }

  function pointCandidateTitle(index) {
    const candidates = pointCandidates(index);
    const current = pointAlternativePosition[index] || 0;
    return candidates
      .slice(0, 3)
      .map(
        (candidate, position) =>
          `${position === current ? "▶ " : ""}#${Number(candidate.index) + 1}: ${Math.round(
            Number(candidate.score) * 100,
          )}% @ ${(candidate.center || []).join(",")}`,
      )
      .join("\n");
  }

  function pointDisplayScore(index) {
    const candidates = pointCandidates(index);
    const position = pointAlternativePosition[index] || 0;
    if (candidates[position]) return Number(candidates[position].score);
    return pointConfidence(index);
  }

  function canCyclePoint(index) {
    return pointCandidates(index).length > 1 && points.length > index;
  }

  function applyPointChoices(updates) {
    if (!points.length) return;
    const nextPositions = [...pointAlternativePosition];
    let nextPoints = points.map((point) => [...point]);
    let nextBoxes = boxes.map((item) => ({ ...item, box: [...item.box] }));
    let changed = false;
    for (const [index, position] of updates) {
      const candidate = pointCandidates(index)[position];
      if (!candidate || index >= nextPoints.length) continue;
      nextPositions[index] = position;
      nextPoints[index] = [
        Number(candidate.center[0]),
        Number(candidate.center[1]),
      ];
      nextBoxes = nextBoxes.map((item) =>
        item.role === "glyph" && Number(item.target_order) === index + 1
          ? {
              ...item,
              box: [...candidate.box],
              reviewed: true,
            }
          : item,
      );
      changed = true;
    }
    if (!changed) return;
    pointAlternativePosition = nextPositions;
    pointsKey = nextPoints.map((point) => point.join(",")).join(";");
    boxes = nextBoxes;
    if (lastSuggestion) {
      const targetBoxes = [1, 2, 3].map(
        (order) =>
          boxes.find(
            (item) =>
              item.role === "glyph" &&
              Number(item.target_order) === order,
          )?.box,
      );
      lastSuggestion = {
        ...lastSuggestion,
        conflicts: detectPointConflicts(nextPoints.slice(0, 3), targetBoxes),
      };
    }
    onSetPoints(nextPoints);
    syncBoxes();
  }

  function cyclePointCandidate(index, direction = 1) {
    const candidates = pointCandidates(index);
    if (candidates.length <= 1) return;
    const current = Number(pointAlternativePosition[index]) || 0;
    const next = (current + direction + candidates.length) % candidates.length;
    applyPointChoices([[index, next]]);
  }

  function fixConflicts() {
    const conflicts = lastSuggestion?.conflicts || [];
    if (!conflicts.length) return;
    const updates = new Map();
    for (const conflict of conflicts) {
      const pair = (conflict.points || [])
        .map((value) => Number(value) - 1)
        .filter((value) => Number.isInteger(value) && value >= 0 && value < 3);
      if (pair.length < 2) continue;
      const [a, b] = pair;
      const marginA = pointMargin(a) ?? pointConfidence(a) ?? 0;
      const marginB = pointMargin(b) ?? pointConfidence(b) ?? 0;
      const target = marginA <= marginB ? a : b;
      if (!canCyclePoint(target)) continue;
      const candidates = pointCandidates(target);
      const current = Number(pointAlternativePosition[target]) || 0;
      updates.set(target, (current + 1) % candidates.length);
    }
    if (updates.size) applyPointChoices([...updates.entries()]);
  }

  function updateBox(id, nextBox) {
    boxes = boxes.map((item) =>
      item.id === id
        ? { ...item, box: clampBox(nextBox, natural), reviewed: true }
        : item,
    );
  }

  function updateBoxObject(next) {
    boxes = boxes.map((item) => (item.id === next.id ? next : item));
    syncBoxes();
  }

  function cycleBox(direction) {
    if (!boxes.length) return;
    const current = boxes.findIndex((item) => item.id === selectedBox);
    const next =
      current === -1
        ? direction > 0
          ? 0
          : boxes.length - 1
        : (current + direction + boxes.length) % boxes.length;
    selectedBox = boxes[next].id;
  }

  function nudgeSelectedBox(dx, dy) {
    if (!selectedItem) return;
    const [x1, y1, x2, y2] = selectedItem.box;
    updateBox(selectedItem.id, [x1 + dx, y1 + dy, x2 + dx, y2 + dy]);
    syncBoxes();
  }

  function resizeSelectedBox(dx, dy) {
    if (!selectedItem) return;
    const [x1, y1, x2, y2] = selectedItem.box;
    updateBox(selectedItem.id, [
      x1,
      y1,
      Math.max(x1 + 2, x2 + dx),
      Math.max(y1 + 2, y2 + dy),
    ]);
    syncBoxes();
  }

  function cycleTargetOrder() {
    if (!selectedItem || selectedItem.role === "prompt") return;
    const max = Math.max(points.length, targetOrderMax, 1);
    const next = nextTargetOrder(selectedItem.target_order, max);
    const nextBox = { ...selectedItem, reviewed: true };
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
    const max = Math.max(promptOrderMax, 1);
    const order = nextPromptOrder(selectedItem.order, max);
    updateBoxObject({ ...selectedItem, order, reviewed: true });
  }

  function markAllReviewed() {
    if (!boxes.length) return;
    boxes = boxes.map((item) => ({ ...item, reviewed: true }));
    syncBoxes();
  }

  function setPromptOrder(event) {
    if (!selectedItem || selectedItem.role !== "prompt") return;
    const order = Math.max(1, Number(event.target.value) || 1);
    updateBoxObject({
      ...selectedItem,
      role: "prompt",
      order,
      reviewed: true,
    });
  }

  function setTargetOrder(event) {
    if (!selectedItem || selectedItem.role === "prompt") return;
    const value = event.target.value;
    const next = { ...selectedItem };
    if (value === "glyph") {
      delete next.target_order;
      delete next.angle;
    } else {
      next.target_order = Math.max(1, Number(value) || 1);
    }
    next.reviewed = true;
    updateBoxObject(next);
  }

  function startPointDrag(event, index) {
    if (mode !== "click" || editBoxes) return;
    event.stopPropagation();
    event.preventDefault();
    onSelectPoint(index);
    const point = naturalPoint(event);
    if (!point) return;
    const orig = points[index] || [0, 0];
    pointDrag = {
      index,
      offsetX: point.x - orig[0],
      offsetY: point.y - orig[1],
      moved: false,
    };
  }

  function onPointMove(event) {
    if (!pointDrag) return;
    const point = naturalPoint(event);
    if (!point) return;
    const [x, y] = clampPoint(
      [point.x - pointDrag.offsetX, point.y - pointDrag.offsetY],
      natural,
    );
    const currentPoint = points[pointDrag.index];
    if (currentPoint && currentPoint[0] === x && currentPoint[1] === y) return;
    pointDrag = { ...pointDrag, moved: true };
    onMovePoint(pointDrag.index, [x, y]);
  }

  function onPointUp() {
    if (!pointDrag) return;
    const dragged = pointDrag;
    pointDrag = null;
    if (dragged.moved && points.length) {
      void loadProposals(true);
    }
  }

  function startDrag(event, item) {
    if (!editBoxes || drawBox) return;
    event.stopPropagation();
    event.preventDefault();
    const point = naturalPoint(event);
    if (!point) return;
    const picked = pickOverlapBox(point, item, boxes, selectedBox);
    selectedBox = picked.id;
    dragging = {
      id: picked.id,
      mode: "move",
      start: point,
      orig: [...picked.box],
    };
    svgEl?.setPointerCapture?.(event.pointerId);
  }

  function startResize(event, item) {
    if (!editBoxes || drawBox) return;
    event.stopPropagation();
    event.preventDefault();
    selectedBox = item.id;
    const point = naturalPoint(event);
    if (!point) return;
    dragging = {
      id: item.id,
      mode: "resize",
      start: point,
      orig: [...item.box],
    };
    svgEl?.setPointerCapture?.(event.pointerId);
  }

  function onSvgDown(event) {
    if (!editBoxes) return;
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
    if (!editBoxes) return;
    const point = naturalPoint(event);
    if (!point) return;
    hoverPoint = point;
    if (drawing) {
      drawing = { ...drawing, x2: point.x, y2: point.y };
      return;
    }
    if (!dragging) return;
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
        const item = makeBox({
          role: "glyph",
          box,
          source: "manual",
          origin: "local",
          reviewed: true,
        });
        boxes = [...boxes, item];
        selectedBox = item.id;
        syncBoxes();
        if (points.length) {
          void loadProposals(true);
        }
      }
      drawing = null;
      drawBox = false;
    }
    if (dragging) {
      dragging = null;
      syncBoxes();
    }
    if (svgEl?.hasPointerCapture?.(event.pointerId)) {
      svgEl.releasePointerCapture(event.pointerId);
    }
  }

  function deleteSelected() {
    if (!canDeleteSelected) return;
    boxes = boxes.filter((item) => item.id !== selectedBox);
    selectedBox = null;
    syncBoxes();
  }

  function toggleRole() {
    if (!selectedItem) return;
    if (selectedItem.role === "prompt") {
      const next = { ...selectedItem, role: "glyph", reviewed: true };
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
        reviewed: true,
      };
      delete next.target_order;
      delete next.angle;
      updateBoxObject(next);
    }
  }

  function toggleReviewed() {
    if (!selectedItem) return;
    updateBoxObject({ ...selectedItem, reviewed: !selectedItem.reviewed });
  }

  function onPromptChars(event) {
    promptChars = event.target.value;
    syncBoxes();
  }

  function toggleEdit() {
    editBoxes = !editBoxes;
    drawBox = false;
    drawing = null;
    dragging = null;
    if (editBoxes) lens = { ...lens, visible: false };
  }

  function handleBoxKey(event) {
    if (event.defaultPrevented) return;
    if (!current || mode !== "click") return;
    const key = event.key.toLowerCase();
    const mod = event.metaKey || event.ctrlKey;
    if (event.altKey) return;
    if (editBoxes && mod && key === "s") {
      event.preventDefault();
      syncBoxes();
      onSave();
      return;
    }
    if (["INPUT", "TEXTAREA", "SELECT"].includes(event.target.tagName)) return;
    if (
      !mod &&
      key === "c" &&
      selectedPoint != null &&
      points[selectedPoint] &&
      !editBoxes
    ) {
      event.preventDefault();
      cyclePointCandidate(selectedPoint, event.shiftKey ? -1 : 1);
      return;
    }
    if (!mod && key === "d") {
      event.preventDefault();
      if (event.shiftKey) resetBoxes();
      else void detectWithModel();
      return;
    }
    if (!editBoxes) {
      if (!mod && key === "e") {
        event.preventDefault();
        toggleEdit();
      }
      return;
    }
    if (event.key === "Tab" && boxes.length) {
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
      if (!selectedItem) return;
      event.preventDefault();
      const [dx, dy] = arrows[event.key];
      const step = event.shiftKey ? 5 : 1;
      if (mod) resizeSelectedBox(dx * step, dy * step);
      else nudgeSelectedBox(dx * step, dy * step);
      return;
    }
    if (mod) return;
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
    } else if (key === "e") {
      event.preventDefault();
      toggleEdit();
    }
  }

</script>

<svelte:window
  on:keydown={handleBoxKey}
  on:pointermove={onPointMove}
  on:pointerup={onPointUp}
/>

<p class="msg">{message}</p>
<div class="toolbar text-view-toolbar">
  {#if mode !== "click"}
    <button
      class="secondary"
      class:active={textView === "single"}
      on:click={() => setTextView("single")}
    >{tr("label.single")}</button>
    <button
      class="secondary"
      class:active={textView === "queue"}
      on:click={() => setTextView("queue")}
    >{tr("label.queue", { count: queue })}</button>
  {/if}
  <button
    class="secondary"
    class:active={paused}
    title={paused ? tr("header.resumeFetchingTitle") : tr("header.stopFetchingTitle")}
    on:click={onToggleFetch}
  >{paused ? tr("header.resumeFetching") : tr("header.stopFetching")}</button>
  {#if paused}
    <span class="status">{tr("header.fetchPaused")}</span>
  {/if}
</div>
{#if mode !== "click" && textView === "queue"}
  <QueueView
    {provider}
    {paused}
    {verifyChecked}
    onVerifyChange={setVerifyChecked}
    onChanged={onQueueChanged}
  />
{:else}
  <p class="hint">{hint}</p>
  {#if !current}
    <p class="empty">
      {paused ? tr("label.waitingPaused") : tr("label.waiting", { prefetch })}
    </p>
  {:else}
  {#if mode === "click" && editBoxes}
    <div class="mode-banner" class:draw={drawBox}>
      <strong>{drawBox ? tr("box.banner.draw") : tr("box.banner.editLabel")}</strong>
      <span>
        {drawBox ? tr("box.banner.drawHint") : tr("box.banner.editLabelHint")}
      </span>
    </div>
  {/if}
  <div class="editor-layout">
    <div class="editor-main">
  <div
    class="stage"
    class:bg-clean={mode === "click" && bgFilter}
    class:box-editing={mode === "click" && editBoxes}
    class:box-drawing={mode === "click" && editBoxes && drawBox}
    on:click={handleClick}
    role="presentation"
  >
    <img bind:this={imgEl} src={displayImage} alt={tr("label.captchaAlt")} draggable="false"
         style={`width:min(${Math.min(natural.w * 2, 860)}px, max(260px, calc((100vh - 265px) * ${(natural.w / Math.max(1, natural.h)).toFixed(4)})))`}
         on:mousemove={handleMove} on:mouseleave={handleLeave} />
    {#if mode === "click"}
      <svg
        bind:this={svgEl}
        class="box-layer"
        class:edit={editBoxes}
        class:draw={editBoxes && drawBox}
        viewBox={`0 0 ${natural.w} ${natural.h}`}
        preserveAspectRatio="none"
        on:pointerdown={onSvgDown}
        on:pointermove={onSvgMove}
        on:pointerup={onSvgUp}
        on:pointerleave={() => (hoverPoint = null)}
      >
        {#each boxes as item (item.id)}
          <rect
            class="box-rect"
            class:prompt={item.role === "prompt"}
            class:target={item.target_order != null}
            class:glyph={item.role === "glyph" && item.target_order == null}
            class:reviewed={item.reviewed}
            class:selected={selectedBox === item.id}
            x={item.box[0]}
            y={item.box[1]}
            width={item.box[2] - item.box[0] + 1}
            height={item.box[3] - item.box[1] + 1}
            on:pointerdown={(event) => startDrag(event, item)}
          />
          {#if editBoxes}
            <text class="box-label" x={item.box[0] + 2} y={item.box[1] + 9}>
              {boxLabel(item)}{item.reviewed ? " ✓" : ""}
            </text>
          {/if}
          {#if editBoxes && selectedBox === item.id}
            <rect
              class="box-handle"
              x={item.box[2] - 4}
              y={item.box[3] - 4}
              width="8"
              height="8"
              on:pointerdown={(event) => startResize(event, item)}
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
    {/if}
    {#each points as point, index}
      <span class="marker"
            class:editable={mode === "click" && !editBoxes}
            class:selected={selectedPoint === index}
            class:dragging={pointDrag && pointDrag.index === index}
            class:conf-low={mode === "click" && pointConfidenceClass(index) === "low"}
            class:conf-medium={mode === "click" && pointConfidenceClass(index) === "medium"}
            class:conf-high={mode === "click" && pointConfidenceClass(index) === "high"}
            title={pointMarkerTitle(index)}
            on:pointerdown={(event) => startPointDrag(event, index)}
            on:dblclick={(event) => {
              event.stopPropagation();
              if (mode === "click" && !editBoxes) cyclePointCandidate(index);
            }}
            on:click={(event) => event.stopPropagation()}
            on:contextmenu={(event) => {
              if (mode !== "click" || editBoxes) return;
              event.preventDefault();
              event.stopPropagation();
              onRemovePoint(index);
            }}
            style={`left:${(point[0] / natural.w) * 100}%;top:${(point[1] / natural.h) * 100}%`}>
        {index + 1}
      </span>
    {/each}
    {#if lens.visible}
      <span
        class="magnifier"
        aria-hidden="true"
        style={`left:${lens.left}px;top:${lens.top}px;background-image:url('${displayImage}');background-size:${lens.w}px ${lens.h}px;background-position:${lens.bgX}px ${lens.bgY}px;`}
      ></span>
    {/if}
  </div>
    {#if mode === "click" && points.length}
      <PairPreviews {boxes} image={displayImage} {natural} chars={promptChars} />
    {/if}
    {#if mode !== "click"}
      <PredictionBox
        suggestion={current.suggestion}
        verifiable={canVerify}
        onUse={() => void verifyRef?.useSuggestion()}
        onVerifySave={() => void verifyRef?.acceptSuggestion()}
      />
    {/if}
    </div>
    <aside class="editor-side">
    {#if mode === "click"}
    <div class="action-dock">
      {#if editBoxes}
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
            {tr("box.helpLabel")}
          </p>
        </details>
      {/if}
      <div class="toolbar">
        <button class="secondary" on:click={onUndo} disabled={!points.length} title={tr("box.undoTitle")}>{tr("box.undo")}</button>
        <button class="secondary" on:click={onClear} disabled={!points.length}>{tr("label.clear")}</button>
        {#if selectedPoint !== null && points[selectedPoint]}
          <button
            class="secondary danger-outline"
            on:click={() => onRemovePoint(selectedPoint)}
            title={tr("label.removePointTitle")}
          >{tr("label.removePoint", { n: selectedPoint + 1 })}</button>
        {/if}
        <button class="primary" on:click={onSave} disabled={!points.length || saving} title={tr("label.savePointsTitle")}>{saving ? tr("common.saving") : tr("label.saveEnter")}</button>
        <button class="secondary" on:click={onSkip} disabled={saving} title={tr("label.skipTitle")}>{tr("label.skipS")}</button>
        <label class="hint">
          <input
            id="magnifier"
            name="magnifier"
            type="checkbox"
            checked={magnifier}
            on:change={toggleMagnifier}
          />
          {tr("label.magnifier")}
        </label>
        <label class="hint" title={tr("label.bgFilterTitle")}>
          <input
            id="bg-filter"
            name="bg-filter"
            type="checkbox"
            checked={bgFilter}
            on:change={toggleBgFilter}
          />
          {tr("label.bgFilter")}
        </label>
        <span class="status">
          {tr("label.pointsCount", { count: points.length })}{#if selectedPoint !== null && points[selectedPoint]}
            · {tr("label.selectedPoint", { n: selectedPoint + 1 })}{/if}
        </span>
      </div>
      <div class="toolbar">
        {#if detectorModels.length}
          <label class="hint">
            {tr("label.detectorModel")}
            <select bind:value={selectedModel} disabled={detecting}>
              {#each detectorModels as model (model.id)}
                <option value={model.id}>
                  {model.name}{model.default ? ` (${tr("label.defaultModel")})` : ""}
                </option>
              {/each}
            </select>
          </label>
        {/if}
        <button
          class="secondary"
          on:click={detectWithModel}
          disabled={!current || detecting || !selectedModel}
          title={tr("label.detectWithModelTitle")}
        >
          {detecting ? tr("label.detecting") : tr("label.detectWithModel")}
        </button>
        <button
          class="secondary"
          on:click={resetBoxes}
          disabled={!boxes.length}
          title={tr("label.resetBoxesTitle")}
        >
          {tr("label.resetBoxes")}
        </button>
        {#if activeModel}
          <span class="status">{tr("label.activeModel", { model: activeModel })}</span>
        {/if}
        <button
          class="secondary"
          class:active={editBoxes}
          on:click={toggleEdit}
          title={tr("box.toggleEditTitle")}
        >
          {editBoxes ? tr("box.doneBoxes") : tr("box.editBoxes")}
        </button>
        {#if editBoxes}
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
            title={tr("box.markAllTitle")}
          >{tr("box.markAllReviewed")}</button>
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
          <span class="status">
            {tr("box.counts", {
              prompt: promptBoxCount,
              target: targetBoxCount,
              points: points.length,
              glyph: distractorCount,
              reviewed: reviewedBoxCount,
              total: boxes.length,
            })}
          </span>
        {/if}
      </div>
      {#if lastSuggestion?.point_confidences?.length}
        <div
          class="point-confidence-row"
          title={tr("label.pointConfidenceTitle")}
        >
          {#each lastSuggestion.point_confidences as _confidence, index}
            {@const displayScore = pointDisplayScore(index)}
            <button
              type="button"
              class={`tag point-conf-tag ${pointConfidenceClass(index)}`}
              title={`${pointCandidateTitle(index)}\n${tr("label.cycleCandidateHint")}`}
              disabled={!canCyclePoint(index)}
              on:click={() => cyclePointCandidate(index)}
            >
              #{index + 1} {Math.round(Number(displayScore ?? 0) * 100)}%{#if pointMargin(index) != null}
                · Δ{Math.round(Number(pointMargin(index)) * 100)}%{/if}{#if pointCandidates(index).length > 1}
                · {Number(pointAlternativePosition[index] || 0) + 1}/{pointCandidates(index).length}{/if}{#if pointHasConflict(index)}
                !{/if}
            </button>
          {/each}
          {#if lastSuggestion.conflicts?.length}
            <span class="tag warn-tag" title={tr("label.conflictDetectedTitle")}>
              {tr("label.conflictDetected", {
                points: lastSuggestion.conflicts
                  .map((item) => (item.points || []).join("↔"))
                  .join(", "),
              })}
            </span>
            <button
              type="button"
              class="secondary point-conflict-fix"
              title={tr("label.fixConflictsTitle")}
              on:click={fixConflicts}
            >{tr("label.fixConflicts")}</button>
          {/if}
        </div>
      {/if}
      {#if modelAccuracy}
        <div
          class="model-accuracy-widget"
          title={tr("gallery.modelAcceptedDetail", {
            accepted: modelAccuracy.accepted,
            total: modelAccuracy.assisted,
          })}
        >
          <div class="model-accuracy-head">
            <span>{tr("label.modelAccuracy")}</span>
            <strong>
              {modelAccuracy.rate != null
                ? `${(Number(modelAccuracy.rate) * 100).toFixed(1)}%`
                : "—"}
            </strong>
          </div>
          <div class="model-accuracy-bar" aria-hidden="true">
            <span
              style={`width:${modelAccuracy.assisted
                ? Math.round(Number(modelAccuracy.rate) * 100)
                : 0}%`}
            ></span>
          </div>
          <div class="model-accuracy-counts">
            <span class="ok">{tr("gallery.outcomeAccepted")} {modelAccuracy.accepted}</span>
            <span class="warn">{tr("gallery.outcomeEdited")} {modelAccuracy.edited}</span>
            <span class="muted">{tr("gallery.modelManual")} {modelAccuracy.manual}</span>
          </div>
          {#if modelAccuracy.points?.length}
            <div class="point-accuracy-list">
              {#each modelAccuracy.points as point}
                <div
                  class="point-accuracy-row"
                  title={tr("gallery.modelPointDetail", {
                    order: point.order,
                    accepted: point.accepted,
                    total: point.total,
                  })}
                >
                  <span class="point-accuracy-label">#{point.order}</span>
                  <span class="point-accuracy-bar" aria-hidden="true">
                    <span
                      style={`width:${point.total
                        ? Math.round(Number(point.rate) * 100)
                        : 0}%`}
                    ></span>
                  </span>
                  <strong>{pct(point.rate)}</strong>
                  <span class="point-accuracy-frac">{point.accepted}/{point.total}</span>
                </div>
              {/each}
            </div>
          {/if}
        </div>
      {/if}
    </div>
  {:else}
    <VerifySection
      bind:this={verifyRef}
      name={current.name}
      suggestion={current.suggestion}
      verifiable={canVerify}
      verifyExpired={Boolean(current.verify_expired)}
      verifyTtlSeconds={current.verify_ttl_seconds || 600}
      {verifyChecked}
      onVerifyChange={setVerifyChecked}
      autoFocus={true}
      globalKeys={true}
      onSave={onTextSave}
      onSkip={onSkip}
    />
  {/if}
    </aside>
  </div>
  {/if}
{/if}
{#if mode !== "click"}
  <HistoryPanel {provider} version={historyVersion} />
{/if}
