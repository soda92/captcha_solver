<script>
  import { onDestroy } from "svelte";

  import HistoryPanel from "./HistoryPanel.svelte";
  import PairPreviews from "./PairPreviews.svelte";
  import PredictionBox from "./PredictionBox.svelte";
  import QueueView from "./QueueView.svelte";
  import VerifySection from "./VerifySection.svelte";
  import { api } from "../lib/api.ts";
  import {
    boxLabel,
    clampBox,
    nextPromptOrder,
    nextTargetOrder,
    pickOverlapBox,
    planTargetAssignments,
  } from "../lib/boxInteraction.ts";
  import { normalizeBox, normalizeProposalTarget } from "../lib/models.ts";
  import { clampPoint } from "../lib/pointEditing.ts";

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
  export let verifyEnabled = false;
  export let paused = false;
  export let onToggleFetch = () => {};

  export let selectedPoint = null;
  export let onAddPoint = () => {};
  export let onSelectPoint = () => {};
  export let onMovePoint = () => {};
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
  $: selectedItem = boxes.find((item) => item.id === selectedBox) || null;
  $: onBoxEditChange(editBoxes);
  $: onTextViewChange(mode === "text" && textView === "queue");
  onDestroy(() => {
    onBoxEditChange(false);
    onTextViewChange(false);
  });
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
        ? `Target boxes ${targetBoxCount}/${points.length}`
        : promptBoxCount < points.length
          ? `Prompt boxes ${promptBoxCount}/${points.length}`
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
      pointsKey = points.map((point) => point.join(",")).join(";");
      lens = { ...lens, visible: false };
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
          boxes = boxes.filter((item) => item.target_order == null);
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
    if (mode !== "click" || editBoxes) return;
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

  async function loadProposals(withPoints = false) {
    if (!current || mode !== "click") return;
    const name = current.name;
    const seq = ++proposalSeq;
    const payload = { name };
    if (withPoints && points.length) payload.points = points;
    try {
      const data = await api("/api/propose", payload);
      if (!current || current.name !== name || seq !== proposalSeq) return;
      if (!photoStart) {
        photoStart = Number(data.photo_start || 0);
      }
      if (!withPoints) {
        boxes = baseProposalBoxes(data);
        selectedBox = null;
      } else {
        const incoming = boxes.some((item) => item.role === "prompt")
          ? boxes
          : baseProposalBoxes(data);
        const prompts = incoming.filter((item) => item.role === "prompt");
        // origin==="local" 的 glyph 框（手动绘制/检测器）跨提议刷新保留；
        // 只有后端生成的 proposal target 会被重建。
        const localBoxes = incoming.filter(
          (item) => item.role === "glyph" && item.origin !== "proposal",
        );
        const serverTargets = (data.target_boxes || [])
          .map(normalizeProposalTarget)
          .filter(Boolean);
        const plan = planTargetAssignments(points, localBoxes, serverTargets);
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
      }
      syncBoxes();
    } catch (_) {
      /* 框提议为尽力而为 */
    }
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
{#if mode !== "click"}
  <div class="toolbar text-view-toolbar">
    <button
      class="secondary"
      class:active={textView === "single"}
      on:click={() => setTextView("single")}
    >Single</button>
    <button
      class="secondary"
      class:active={textView === "queue"}
      on:click={() => setTextView("queue")}
    >Queue ({queue})</button>
    <button
      class="secondary"
      class:active={paused}
      title={paused ? "Resume automatic CAPTCHA fetching" : "Stop automatic CAPTCHA fetching"}
      on:click={onToggleFetch}
    >{paused ? "Resume fetching" : "Stop fetching"}</button>
    {#if paused}
      <span class="status">fetch paused</span>
    {/if}
  </div>
{/if}
{#if mode !== "click" && textView === "queue"}
  <QueueView
    {provider}
    {verifyChecked}
    onVerifyChange={setVerifyChecked}
    onChanged={onQueueChanged}
  />
{:else}
  <p class="hint">{hint}</p>
  {#if !current}
    <p class="empty">
      Waiting for images. Fetching starts automatically when fewer than
      {prefetch} are queued.
    </p>
  {:else}
  {#if mode === "click" && editBoxes}
    <div class="mode-banner" class:draw={drawBox}>
      <strong>{drawBox ? "DRAW BOX" : "EDIT BOXES"}</strong>
      <span>
        {drawBox
          ? "Drag on the image to draw one glyph box · Esc or N cancels"
          : "Drag a box to move · corner handle to resize · click an overlapping box again to cycle underneath · select + Delete to remove"}
      </span>
    </div>
  {/if}
  <div class="editor-layout">
    <div class="editor-main">
  <div
    class="stage"
    class:box-editing={mode === "click" && editBoxes}
    class:box-drawing={mode === "click" && editBoxes && drawBox}
    on:click={handleClick}
    role="presentation"
  >
    <img bind:this={imgEl} src={current.image} alt="captcha" draggable="false"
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
            title={mode === "click"
              ? `Point ${index + 1}: click to select · drag to move · Delete removes`
              : undefined}
            on:pointerdown={(event) => startPointDrag(event, index)}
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
        style={`left:${lens.left}px;top:${lens.top}px;background-image:url('${current.image}');background-size:${lens.w}px ${lens.h}px;background-position:${lens.bgX}px ${lens.bgY}px;`}
      ></span>
    {/if}
  </div>
    {#if mode === "click" && points.length}
      <PairPreviews {boxes} image={current.image} {natural} chars={promptChars} />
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
        {#if boxWarning}
          <p class="hint warn dock-line">{boxWarning}</p>
        {/if}
        <details class="shortcut-help">
          <summary>Shortcuts &amp; legend</summary>
          <p class="dock-hint">
            Blue = prompt · green = target · gray = glyph. Click an overlapping
            box again to cycle to the box underneath it. Keyboard: Tab next box ·
            arrows nudge (Shift=5px) · Ctrl+arrows resize · P prompt/glyph ·
            O prompt order · T target order · R reviewed · A all reviewed ·
            Delete remove · N draw · Ctrl+S save.
          </p>
        </details>
      {/if}
      <div class="toolbar">
        <button class="secondary" on:click={onUndo} disabled={!points.length} title="Undo last click (Ctrl+Z)">Undo (Ctrl+Z)</button>
        <button class="secondary" on:click={onClear} disabled={!points.length}>Clear</button>
        {#if selectedPoint !== null && points[selectedPoint]}
          <button
            class="secondary danger-outline"
            on:click={() => onRemovePoint(selectedPoint)}
            title="Remove the selected point (Delete / Backspace)"
          >Remove point {selectedPoint + 1} (Del)</button>
        {/if}
        <button class="primary" on:click={onSave} disabled={!points.length} title="Save points (Enter)">Save (Enter)</button>
        <button class="secondary" on:click={onSkip} title="Skip image (S)">Skip (S)</button>
        <label class="hint">
          <input
            id="magnifier"
            name="magnifier"
            type="checkbox"
            checked={magnifier}
            on:change={toggleMagnifier}
          />
          Magnifier
        </label>
        <span class="status">
          {points.length} point{points.length === 1 ? "" : "s"}{#if selectedPoint !== null && points[selectedPoint]}
            · selected #{selectedPoint + 1}{/if}
        </span>
      </div>
      <div class="toolbar">
        <button
          class="secondary"
          class:active={editBoxes}
          on:click={toggleEdit}
          title="Toggle box editing (Escape exits draw mode)"
        >
          {editBoxes ? "Done boxes (E)" : "Edit boxes (E)"}
        </button>
        {#if editBoxes}
          <button
            class="secondary mode-toggle"
            class:active={drawBox}
            title={drawBox ? "Cancel drawing (Esc)" : "Draw a new glyph box (N)"}
            on:click={() => {
              drawBox = !drawBox;
              drawing = null;
              if (drawBox) selectedBox = null;
            }}
          >
            {drawBox ? "Drawing… (N/Esc)" : "+ Glyph box (N)"}
          </button>
          <button
            class="secondary danger-outline"
            title="Remove the selected box (Delete / Backspace)"
            on:click={deleteSelected}
            disabled={!canDeleteSelected}
          >
            − Remove box (Del)
          </button>
          <button
            class="secondary reviewed-toggle"
            class:active={selectedItem?.reviewed}
            title="Toggle reviewed mark on the selected box (R)"
            on:click={toggleReviewed}
            disabled={!selectedItem}
          >
            {selectedItem?.reviewed ? "✓ Reviewed (R)" : "Mark reviewed (R)"}
          </button>
          <button
            class="secondary"
            on:click={markAllReviewed}
            disabled={!boxes.length || reviewedBoxCount === boxes.length}
            title="Mark every box in this sample reviewed (A)"
          >Mark all reviewed (A)</button>
          <button
            class="secondary"
            title="Switch prompt / glyph role (P)"
            on:click={toggleRole}
            disabled={!selectedItem}
          >
            Prompt ⇄ Glyph (P)
          </button>
          {#if selectedItem}
            <span class="tag selected-tag">
              selected {boxLabel(selectedItem)}
              {selectedItem.reviewed ? " · reviewed" : " · unreviewed"}
            </span>
            {#if selectedItem.role === "prompt"}
              <label class="hint">
                prompt #
                <select value={selectedItem.order ?? 1} on:change={setPromptOrder}>
                  {#each Array(Math.max(promptOrderMax, 3)).fill(0) as _, i}
                    <option value={i + 1}>{i + 1}</option>
                  {/each}
                </select>
              </label>
            {:else}
              <label class="hint">
                role
                <select
                  value={selectedItem.target_order ?? "glyph"}
                  on:change={setTargetOrder}
                >
                  <option value="glyph">glyph (distractor)</option>
                  {#each Array(Math.max(targetOrderMax, 3)).fill(0) as _, i}
                    <option value={i + 1}>target {i + 1}</option>
                  {/each}
                </select>
              </label>
            {/if}
          {/if}
          <label class="hint">
            prompt chars
            <input
              type="text"
              value={promptChars}
              on:input={onPromptChars}
              placeholder="optional"
              style="width:100px"
            />
          </label>
          <span class="status">
            {promptBoxCount} prompt · {targetBoxCount}/{points.length} target ·
            {distractorCount} glyph · {reviewedBoxCount}/{boxes.length} reviewed
          </span>
        {/if}
      </div>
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
