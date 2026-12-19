<script>
  import PairPreviews from "./PairPreviews.svelte";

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
  let hideReviewed = false;
  let undoStack = [];
  let redoStack = [];
  let quickSaving = false;
  let copiedLink = false;
  let lastEditRequest = -1;

  $: entry = entries[index];
  $: kind = entry ? entry.kind || mode : "click";
  $: natural = { w: (entry && entry.width) || 272, h: (entry && entry.height) || 192 };
  $: pointCount = points.length;
  $: entrySha = entry ? entry.image_sha256 || "" : "";
  $: if (entrySha !== loadedSha) {
    loadedSha = entrySha;
    editing = false;
    saving = false;
    quickSaving = false;
    drawBox = false;
    drawing = null;
    dragging = null;
    selectedBox = null;
    loadBoxesFromEntry(entry);
  }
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
      ? `Target boxes ${targetBoxCount}/${pointCount}`
      : promptBoxCount < pointCount
        ? `Prompt boxes ${promptBoxCount}/${pointCount}`
        : "";

  $: meta = entry
    ? [
        `label: ${entry.label || ""}`,
        `kind: ${kind}`,
        `verified: ${entry.verified ? "yes" : "no"}`,
        `points: ${JSON.stringify(entry.points || [])}`,
        `boxes: ${(entry.boxes || []).length} (${entry.boxes_source || "none"})`,
        `reviewed boxes: ${(entry.boxes || []).filter((b) => b.reviewed).length}/${(entry.boxes || []).length}`,
        `photo_start: ${entry.photo_start ?? ""}`,
        `prompt_chars: ${(entry.prompt_chars || []).join("")}`,
        `gateway: ${entry.gateway || ""}`,
        `captured: ${entry.captured_at || ""}`,
        `source: ${entry.source || ""}`,
        `sha256: ${entry.image_sha256 || ""}`,
      ].join("\n")
    : "";

  function makeBox(raw) {
    return { id: ++boxSeq, role: "glyph", ...raw };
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
    const current = selectedItem.target_order ?? 0;
    const next = current >= max ? null : current + 1;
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
    pushHistory();
    const max = Math.max(promptOrderMax, 1);
    const current = Number(selectedItem.order) || 1;
    const order = current >= max ? 1 : current + 1;
    updateBoxObject({ ...selectedItem, order, reviewed: true });
  }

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

  function clampBox(box) {
    const x1 = Math.max(0, Math.min(natural.w - 2, Math.round(box[0])));
    const y1 = Math.max(0, Math.min(natural.h - 2, Math.round(box[1])));
    const x2 = Math.max(x1 + 1, Math.min(natural.w - 1, Math.round(box[2])));
    const y2 = Math.max(y1 + 1, Math.min(natural.h - 1, Math.round(box[3])));
    return [x1, y1, x2, y2];
  }

  function updateBox(id, nextBox) {
    boxes = boxes.map((item) =>
      item.id === id
        ? { ...item, box: clampBox(nextBox), reviewed: true }
        : item,
    );
  }

  function updateBoxObject(next) {
    boxes = boxes.map((item) => (item.id === next.id ? next : item));
  }

  function boxesAtPoint(point, list) {
    return list.filter((candidate) => {
      const [x1, y1, x2, y2] = candidate.box;
      return (
        point.x >= x1 &&
        point.x <= x2 &&
        point.y >= y1 &&
        point.y <= y2
      );
    });
  }

  function pickOverlapBox(point, clicked, list) {
    const hits = boxesAtPoint(point, list);
    if (hits.length <= 1) return clicked;
    const stacked = [...hits].reverse();
    const currentIndex = stacked.findIndex((item) => item.id === selectedBox);
    if (currentIndex === -1) return stacked[0] || clicked;
    return stacked[(currentIndex + 1) % stacked.length];
  }

  function startDrag(event, item) {
    if (!editing || drawBox) return;
    event.stopPropagation();
    event.preventDefault();
    const point = naturalPoint(event);
    if (!point) return;
    const picked = pickOverlapBox(point, item, shownBoxes);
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
      ]);
      if (box[2] - box[0] >= 4 && box[3] - box[1] >= 4) {
        pushHistory();
        const item = makeBox({
          role: "glyph",
          box,
          source: "manual",
          reviewed: true,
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

  function setPromptOrder(event) {
    if (!selectedItem || selectedItem.role !== "prompt") return;
    pushHistory();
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
    pushHistory();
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
  }

  function onWindowUp() {
    if (pointDrag) pointDrag = null;
  }

  function startEdit() {
    loadBoxesFromEntry(entry);
    editing = true;
    drawBox = false;
    drawing = null;
    dragging = null;
    const firstUnreviewed = boxes.find((item) => !item.reviewed);
    selectedBox = (firstUnreviewed || boxes[0])?.id ?? null;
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

  async function saveBoxes() {
    if (!entry || !canSaveBoxes || saving) return;
    saving = true;
    const payload = boxes.map((item) => {
      const { id, ...rest } = item;
      return rest;
    });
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

  async function quickMarkReviewed() {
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
    if (result && typeof result === "object") {
      loadBoxesFromEntry(result);
    } else if (result) {
      boxes = boxes.map((item) => ({ ...item, reviewed: true }));
    }
  }

  async function copyLink() {
    try {
      await navigator.clipboard.writeText(window.location.href);
    } catch (_) {
      window.prompt("Copy sample link", window.location.href);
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
          void quickMarkReviewed();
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
  Confirmed samples. Green = your clicks, orange = the solver's prediction.
  {#if entry?.verified}✓ This sample was verified against the gateway.{/if}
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
    <option value="all">all</option>
    <option value="verified">verified</option>
    <option value="unverified">unverified</option>
    {#if mode === "click"}
      <option value="missing-boxes">missing boxes</option>
      <option value="auto-boxes">auto boxes</option>
      <option value="reviewed-boxes">reviewed boxes</option>
      <option value="unreviewed-boxes">unreviewed glyphs</option>
    {/if}
  </select>
  <span class="status">{entries.length} shown</span>
  {#if entry}
    <button
      class="secondary"
      on:click={copyLink}
      title="Copy URL with provider, tab and sample SHA"
    >{copiedLink ? "Link copied!" : "Copy link"}</button>
  {/if}
  {#if kind === "click" && entry && !editing}
    <button class="secondary" on:click={startEdit}>Edit points &amp; boxes (E)</button>
    <button class="secondary" on:click={onNextUnreviewed}>Next unreviewed (U)</button>
  {/if}
</div>
{#if !entries.length}
  <p class="empty">
    {filter === "all" ? "No labeled samples yet." : `No ${filter} samples.`}
  </p>
{:else if entry}
  {#if editing}
    <div class="mode-banner" class:draw={drawBox}>
      <strong>{drawBox ? "DRAW BOX" : "EDIT POINTS & BOXES"}</strong>
      <span>
        {drawBox
          ? "Drag on the image to draw one glyph box · Esc or N cancels"
          : "Drag numbered markers to move points · drag boxes to move · click an overlapping box again to cycle underneath · corner handle resizes · select + Delete removes"}
      </span>
    </div>
  {/if}
  <div class="editor-layout">
    <div class="editor-main">
  <div
    class="stage review"
    class:box-editing={editing}
    class:box-drawing={editing && drawBox}
  >
    <img bind:this={imgEl} src={imageUrl(entry)} alt="labeled captcha" draggable="false"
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
        title={editing ? `Drag point ${i + 1}` : undefined}
        on:pointerdown={(event) => startPointDrag(event, i)}
        style={`left:${(point[0] / natural.w) * 100}%;top:${(point[1] / natural.h) * 100}%`}
      >
        {i + 1}
      </span>
    {/each}
    {#if prediction && prediction.coordinates && !editing}
      {#each prediction.coordinates as point, i}
        <span class="marker predicted"
              title={`error ${prediction.errors?.[i] ?? "?"} px`}
              style={`left:${(point[0] / natural.w) * 100}%;top:${(point[1] / natural.h) * 100}%`}>
          {i + 1}
        </span>
      {/each}
    {/if}
  </div>
  {#if kind === "click" && boxes.length}
    <PairPreviews
      {boxes}
      image={imageUrl(entry)}
      {natural}
      chars={promptChars}
    />
  {/if}
    </div>
    <aside class="editor-side">
  {#if editing}
    <div class="action-dock">
      {#if boxWarning}
        <p class="hint warn dock-line">{boxWarning}</p>
      {/if}
      <details class="shortcut-help">
        <summary>Shortcuts &amp; legend</summary>
        <p class="dock-hint">
          Blue = prompt · green = target · gray = glyph. Click an overlapping
          box again to cycle to the box underneath it. Keyboard: Tab/Shift+Tab
          next box · arrows nudge (Shift=5px) · Ctrl+arrows resize (Shift=5px) ·
          P prompt/glyph · O prompt order · T target order · R reviewed (✓) ·
          A mark all reviewed · H hide reviewed · Delete remove · N draw mode ·
          Ctrl+Z undo · Ctrl+S save. Click Save boxes to persist changes.
        </p>
      </details>
      <div class="toolbar">
        <button
          class="secondary"
          on:click={undo}
          disabled={!undoStack.length}
          title="Undo last box/point edit (Ctrl+Z)"
        >↶ Undo (Ctrl+Z)</button>
        <button
          class="secondary"
          on:click={redo}
          disabled={!redoStack.length}
          title="Redo edit (Ctrl+Shift+Z)"
        >↷ Redo (Ctrl+Shift+Z)</button>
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
          title="Mark every box in this sample reviewed"
        >Mark all reviewed (A)</button>
        <label class="hint">
          <input
            type="checkbox"
            checked={hideReviewed}
            on:change={toggleHideReviewed}
          />
          Hide reviewed (H)
        </label>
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
        <button
          class="primary"
          on:click={saveBoxes}
          disabled={!canSaveBoxes || saving}
        >
          {saving ? "Saving…" : "Save boxes (Ctrl+S)"}
        </button>
        <button class="secondary" on:click={cancelEdit} disabled={saving}>
          Cancel
        </button>
        <span class="status">
          {promptBoxCount} prompt · {targetBoxCount}/{pointCount} target ·
          {distractorCount} glyph · {reviewedBoxCount}/{boxes.length} reviewed
        </span>
      </div>
    </div>
  {:else}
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
    <div class="action-dock">
      <div class="toolbar">
        <button class="secondary" on:click={onPrev} disabled={index === 0}>← Previous</button>
        <button class="secondary" on:click={onNext} disabled={index >= entries.length - 1}>Next →</button>
        {#if kind === "click"}
          <button
            class="secondary reviewed-toggle"
            class:active={allBoxesReviewed}
            title={canQuickReview
              ? "Mark all boxes in this sample reviewed and save (R)"
              : allBoxesReviewed
                ? "All boxes are reviewed"
                : "Fix missing prompt/target boxes with Edit first"}
            on:click={quickMarkReviewed}
            disabled={!canQuickReview || quickSaving}
          >
            {quickSaving
              ? "Saving…"
              : allBoxesReviewed
                ? "✓ Reviewed"
                : "✓ Mark reviewed (R)"}
          </button>
        {/if}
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
    </div>
  {/if}
    </aside>
  </div>
{/if}
