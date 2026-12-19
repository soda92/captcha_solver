// 点击框编辑共用的纯几何/选择逻辑（LabelTab 与 ReviewTab 共享）。

import type { BoxRect, Point, PointConflict, ProposalTarget } from "./models.ts";

interface NaturalSize {
  w: number;
  h: number;
}

interface PointXY {
  x: number;
  y: number;
}

export function boxContainsPoint(box: BoxRect, point: PointXY): boolean {
  const [x1, y1, x2, y2] = box;
  return point.x >= x1 && point.x <= x2 && point.y >= y1 && point.y <= y2;
}

export function boxesAtPoint<T extends { box: BoxRect }>(
  point: PointXY,
  boxes: T[],
): T[] {
  return (boxes || []).filter((candidate) =>
    boxContainsPoint(candidate.box, point),
  );
}

// 后绘制的框在视觉上层；同一点再次点击时循环切到下一层重叠框。
export function pickOverlapBox<T extends { id: number; box: BoxRect }>(
  point: PointXY,
  clicked: T,
  boxes: T[],
  selectedId: number | null,
): T {
  const hits = boxesAtPoint(point, boxes);
  if (hits.length <= 1) return clicked;
  const stacked = [...hits].reverse();
  const currentIndex = stacked.findIndex((item) => item.id === selectedId);
  if (currentIndex === -1) return stacked[0] || clicked;
  return stacked[(currentIndex + 1) % stacked.length];
}

export function clampBox(
  box: ArrayLike<number>,
  natural: NaturalSize,
): BoxRect {
  const x1 = Math.max(0, Math.min(natural.w - 2, Math.round(box[0])));
  const y1 = Math.max(0, Math.min(natural.h - 2, Math.round(box[1])));
  const x2 = Math.max(x1 + 1, Math.min(natural.w - 1, Math.round(box[2])));
  const y2 = Math.max(y1 + 1, Math.min(natural.h - 1, Math.round(box[3])));
  return [x1, y1, x2, y2];
}

function boxIou(a: BoxRect, b: BoxRect): number {
  const x1 = Math.max(a[0], b[0]);
  const y1 = Math.max(a[1], b[1]);
  const x2 = Math.min(a[2], b[2]);
  const y2 = Math.min(a[3], b[3]);
  if (x2 < x1 || y2 < y1) return 0;
  const intersection = (x2 - x1 + 1) * (y2 - y1 + 1);
  const areaA = (a[2] - a[0] + 1) * (a[3] - a[1] + 1);
  const areaB = (b[2] - b[0] + 1) * (b[3] - b[1] + 1);
  return intersection / Math.max(1, areaA + areaB - intersection);
}

/** 检测三个已分配目标框之间的重叠 / 占用 / 过近冲突。 */
export function detectPointConflicts(
  points: Point[],
  boxes: Array<BoxRect | null | undefined>,
): PointConflict[] {
  const conflicts: PointConflict[] = [];
  for (let i = 0; i < 3; i += 1) {
    for (let j = i + 1; j < 3; j += 1) {
      const pointI = points[i];
      const pointJ = points[j];
      const boxI = boxes[i];
      const boxJ = boxes[j];
      if (!pointI || !pointJ || !boxI || !boxJ) continue;
      const inside =
        boxContainsPoint(boxI, { x: pointJ[0], y: pointJ[1] }) ||
        boxContainsPoint(boxJ, { x: pointI[0], y: pointI[1] });
      const overlaps =
        boxI[0] >= boxJ[0] &&
        boxI[1] >= boxJ[1] &&
        boxI[2] <= boxJ[2] &&
        boxI[3] <= boxJ[3]
          ? true
          : boxJ[0] >= boxI[0] &&
              boxJ[1] >= boxI[1] &&
              boxJ[2] <= boxI[2] &&
              boxJ[3] <= boxI[3]
            ? true
            : boxIou(boxI, boxJ) > 0.1;
      const close = Math.hypot(pointI[0] - pointJ[0], pointI[1] - pointJ[1]) < 8;
      if (inside) conflicts.push({ points: [i + 1, j + 1], reason: "occupies" });
      else if (overlaps) conflicts.push({ points: [i + 1, j + 1], reason: "overlap" });
      else if (close) conflicts.push({ points: [i + 1, j + 1], reason: "close" });
    }
  }
  return conflicts;
}

/** 把目标框降级为普通字形框，保留边界框作为干扰项，避免移动点后旧框消失。 */
export function demoteTargetBoxes<
  T extends {
    role?: string;
    target_order?: number | null;
    angle?: number | null;
    origin?: string;
  },
>(boxes: T[]): T[] {
  return (boxes || []).map((item) => {
    if (item.role !== "glyph" || item.target_order == null) return item;
    const next = { ...item, origin: "local" } as T;
    delete next.target_order;
    delete next.angle;
    return next;
  });
}

export function boxLabel(item: {
  role?: string;
  order?: number | null;
  target_order?: number | null;
}): string {
  if (item.role === "prompt") return `P${item.order ?? ""}`;
  if (item.target_order != null) return `T${item.target_order}`;
  return "G";
}

export function nextTargetOrder(
  current: number | null | undefined,
  max: number,
): number | null {
  const value = current ?? 0;
  return value >= max ? null : value + 1;
}

export function nextPromptOrder(
  current: number | string | null | undefined,
  max: number,
): number {
  const value = Number(current) || 1;
  return value >= max ? 1 : value + 1;
}

/**
 * 点到框的代价：包含框优先；重叠时按框中心距离区分；框外按距离衰减。
 * 返回 null 表示超过 maxOutside。
 */
export function pointBoxCost(
  point: Point,
  box: BoxRect,
  maxOutside = 25,
): number | null {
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

export interface TargetAssignment {
  order: number;
  localId: number | null;
  serverTarget: ProposalTarget | null;
}

/**
 * 为每个点击点分配目标框：
 * 1. 优先使用当前画布上的本地 glyph 框（含手动绘制的框），并保证互不复用；
 * 2. 只有本地没有合适框时才回退到后端 proposal target，避免“手动框画好了
 *    却仍选中旁边检测框”的问题。
 */
export function planTargetAssignments(
  points: Point[],
  localBoxes: Array<{ id: number; box: BoxRect }>,
  serverTargets: ProposalTarget[],
): TargetAssignment[] {
  const serverByOrder = new Map<number, ProposalTarget>();
  for (const target of serverTargets || []) {
    const order = Number(target.order);
    if (Number.isFinite(order)) serverByOrder.set(order, target);
  }
  const count = (points || []).length;
  if (!count) return [];
  type Option = {
    kind: "local" | "server" | "none";
    localId: number | null;
    serverTarget?: ProposalTarget;
    cost: number;
  };
  const optionsPerPoint: Option[][] = points.map((point, index) => {
    const order = index + 1;
    const localOptions = (localBoxes || [])
      .map((item): Option | null => {
        const cost = pointBoxCost(point, item.box, 25);
        if (cost === null) return null;
        // 本地包含框排在最优先；框外本地框排在后面。
        const outside = cost >= 1_000_000;
        return {
          kind: "local",
          localId: item.id ?? null,
          cost: (outside ? 1_000_000_000 : 0) + cost,
        };
      })
      .filter((item): item is Option => item !== null)
      .sort((a, b) => a.cost - b.cost)
      .slice(0, 4);
    const target = serverByOrder.get(order) || null;
    const options: Option[] = [...localOptions];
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
        serverTarget: target || undefined,
        cost: 1_000_000_000,
      });
    }
    // 相同代价时优先本地框，避免重复保留 proposal target。
    options.sort((a, b) => a.cost - b.cost || (a.kind === "local" ? -1 : 1));
    return options;
  });

  const used = new Set<number>();
  let bestCost = Infinity;
  let best: Option[] | null = null;
  function search(index: number, total: number, current: Option[]) {
    if (total >= bestCost) return;
    if (index === count) {
      bestCost = total;
      best = current.slice();
      return;
    }
    for (const option of optionsPerPoint[index]) {
      if (option.kind === "local" && option.localId != null) {
        if (used.has(option.localId)) continue;
      }
      if (option.kind === "local" && option.localId != null) {
        used.add(option.localId);
      }
      current.push(option);
      search(index + 1, total + option.cost, current);
      current.pop();
      if (option.kind === "local" && option.localId != null) {
        used.delete(option.localId);
      }
    }
  }
  search(0, 0, []);
  const chosen = best || optionsPerPoint.map((options) => options[0]);
  return chosen.map((option, index) => ({
    order: index + 1,
    localId: option.kind === "local" ? option.localId : null,
    serverTarget: serverByOrder.get(index + 1) || null,
  }));
}

/**
 * 根据当前点击点重新把目标顺序分配给包含它们的字形框。
 * 某个点移动到另一个框后，新框获得对应 target_order，旧框降级为普通字形框。
 */
export function applyTargetAssignments<
  T extends {
    id: number;
    role?: string;
    box: BoxRect;
    target_order?: number | null;
    angle?: number | null;
    reviewed?: boolean;
  },
>(boxes: T[], points: Point[]): T[] {
  const glyphBoxes = boxes
    .filter((item) => item.role === "glyph")
    .map((item) => ({ id: item.id, box: item.box }));
  const plan = planTargetAssignments(points, glyphBoxes, []);
  const orderByBox = new Map<number, number>();
  for (const assignment of plan) {
    if (assignment.localId != null) {
      orderByBox.set(assignment.localId, assignment.order);
    }
  }
  return boxes.map((item) => {
    if (item.role !== "glyph") return item;
    const order = orderByBox.get(item.id);
    if (order != null) {
      if (item.target_order === order) return item;
      return { ...item, target_order: order, reviewed: true };
    }
    if (item.target_order != null) {
      const next = { ...item };
      delete next.target_order;
      delete next.angle;
      return next;
    }
    return item;
  });
}
