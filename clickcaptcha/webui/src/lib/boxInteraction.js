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
