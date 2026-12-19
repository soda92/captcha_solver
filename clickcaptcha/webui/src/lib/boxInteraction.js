// 点击框编辑共用的纯几何/选择逻辑（LabelTab 与 ReviewTab 共享）。

export function boxContainsPoint(box, point) {
  const [x1, y1, x2, y2] = box;
  return point.x >= x1 && point.x <= x2 && point.y >= y1 && point.y <= y2;
}

export function boxesAtPoint(point, boxes) {
  return (boxes || []).filter((candidate) =>
    boxContainsPoint(candidate.box, point),
  );
}

// 后绘制的框在视觉上层；同一点再次点击时循环切到下一层重叠框。
export function pickOverlapBox(point, clicked, boxes, selectedId) {
  const hits = boxesAtPoint(point, boxes);
  if (hits.length <= 1) return clicked;
  const stacked = [...hits].reverse();
  const currentIndex = stacked.findIndex((item) => item.id === selectedId);
  if (currentIndex === -1) return stacked[0] || clicked;
  return stacked[(currentIndex + 1) % stacked.length];
}

export function clampBox(box, natural) {
  const x1 = Math.max(0, Math.min(natural.w - 2, Math.round(box[0])));
  const y1 = Math.max(0, Math.min(natural.h - 2, Math.round(box[1])));
  const x2 = Math.max(x1 + 1, Math.min(natural.w - 1, Math.round(box[2])));
  const y2 = Math.max(y1 + 1, Math.min(natural.h - 1, Math.round(box[3])));
  return [x1, y1, x2, y2];
}

export function boxLabel(item) {
  if (item.role === "prompt") return `P${item.order ?? ""}`;
  if (item.target_order != null) return `T${item.target_order}`;
  return "G";
}

export function nextTargetOrder(current, max) {
  const value = current ?? 0;
  return value >= max ? null : value + 1;
}

export function nextPromptOrder(current, max) {
  const value = Number(current) || 1;
  return value >= max ? 1 : value + 1;
}

/**
 * 点到框的代价：包含框优先；重叠时按框中心距离区分；框外按距离衰减。
 * 返回 null 表示超过 maxOutside。
 * @param {[number, number]} point
 * @param {number[]} box
 * @param {number} maxOutside
 */
export function pointBoxCost(point, box, maxOutside = 25) {
  const [x1, y1, x2, y2] = box;
  const dx = Math.max(x1 - point[0], 0, point[0] - x2);
  const dy = Math.max(y1 - point[1], 0, point[1] - y2);
  const outside = Math.hypot(dx, dy);
  if (outside > maxOutside) return null;
  const cx = (x1 + x2) / 2;
  const cy = (y1 + y2) / 2;
  const center = Math.hypot(point[0] - cx, point[1] - cy);
  return (outside > 0 ? 1_000_000 : 0) + outside * 100 + center;
}

/**
 * 为每个点击点分配目标框：
 * 1. 优先使用当前画布上的本地 glyph 框（含手动绘制的框），并保证互不复用；
 * 2. 只有本地没有合适框时才回退到后端 proposal target，避免“手动框画好了
 *    却仍选中旁边检测框”的问题。
 * @param {Array<[number, number]>} points
 * @param {Array<{id:number, box:number[]}>} localBoxes
 * @param {Array<{order:number, box:number[], angle?:number, source?:string}>} serverTargets
 */
export function planTargetAssignments(points, localBoxes, serverTargets) {
  const serverByOrder = new Map();
  for (const target of serverTargets || []) {
    const order = Number(target.order);
    if (Number.isFinite(order)) serverByOrder.set(order, target);
  }
  const count = (points || []).length;
  if (!count) return [];
  const optionsPerPoint = points.map((point, index) => {
    const order = index + 1;
    const localOptions = (localBoxes || [])
      .map((item) => {
        const cost = pointBoxCost(point, item.box, 25);
        if (cost === null) return null;
        // 本地包含框排在最优先；框外本地框排在后面。
        const outside = cost >= 1_000_000;
        return {
          kind: "local",
          localId: item.id,
          box: item.box,
          cost: (outside ? 1_000_000_000 : 0) + cost,
        };
      })
      .filter(Boolean)
      .sort((a, b) => a.cost - b.cost)
      .slice(0, 4);
    const target = serverByOrder.get(order) || null;
    const options = [...localOptions];
    if (target) {
      const cost = pointBoxCost(point, target.box, Infinity) ?? 1_000_000;
      const outside = cost >= 1_000_000;
      options.push({
        kind: "server",
        localId: null,
        serverTarget: target,
        cost: (outside ? 5_000_000 : 10_000_000) + cost,
      });
    }
    if (!options.length) {
      options.push({
        kind: "none",
        localId: null,
        serverTarget: target,
        cost: 1_000_000_000,
      });
    }
    // 相同代价时优先本地框，避免重复保留 proposal target。
    options.sort((a, b) => a.cost - b.cost || (a.kind === "local" ? -1 : 1));
    return options;
  });

  const used = new Set();
  let bestCost = Infinity;
  let best = null;
  function search(index, total, current) {
    if (total >= bestCost) return;
    if (index === count) {
      bestCost = total;
      best = current.slice();
      return;
    }
    for (const option of optionsPerPoint[index]) {
      if (option.kind === "local" && used.has(option.localId)) continue;
      if (option.kind === "local") used.add(option.localId);
      current.push(option);
      search(index + 1, total + option.cost, current);
      current.pop();
      if (option.kind === "local") used.delete(option.localId);
    }
  }
  search(0, 0, []);
  if (!best) best = optionsPerPoint.map((options) => options[0]);
  return best.map((option, index) => ({
    order: index + 1,
    localId: option.kind === "local" ? option.localId : null,
    serverTarget: serverByOrder.get(index + 1) || null,
  }));
}
