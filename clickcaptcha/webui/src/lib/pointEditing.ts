// 点击点编辑的纯函数（Label/Review 共用，便于无浏览器测试）。

import type { Point } from "./models.ts";

interface NaturalSize {
  w: number;
  h: number;
}

export function clampPoint(point: Point, natural: NaturalSize): Point {
  const x = Math.max(0, Math.min(natural.w - 1, Math.round(point[0])));
  const y = Math.max(0, Math.min(natural.h - 1, Math.round(point[1])));
  return [x, y];
}

export function nudgePoint(
  points: Point[],
  index: number,
  dx: number,
  dy: number,
  natural: NaturalSize,
): Point[] {
  const base = points[index];
  if (!base) return points;
  const next = clampPoint([base[0] + dx, base[1] + dy], natural);
  return points.map((point, current) => (current === index ? next : point));
}

export function removePointAt(
  points: Point[],
  index: number,
  selectedPoint: number | null,
): { points: Point[]; selectedPoint: number | null } {
  const next = points.filter((_, current) => current !== index);
  let selected = selectedPoint;
  if (selected === index) {
    selected = next.length ? Math.min(index, next.length - 1) : null;
  } else if (selected !== null && selected > index) {
    selected -= 1;
  }
  return { points: next, selectedPoint: selected };
}

export function activePointIndex(
  points: Point[],
  selectedPoint: number | null,
): number {
  if (selectedPoint !== null && selectedPoint < points.length) {
    return selectedPoint;
  }
  return points.length ? points.length - 1 : -1;
}
