// 前端框/点数据模型与 API 边界转换；组件内只使用统一的 BoxModel。

export type BoxRect = [number, number, number, number];
export type Point = [number, number];
export type BoxRole = "prompt" | "glyph";
export type BoxOrigin = "local" | "proposal";
export type BoxSource =
  | "caption"
  | "manual"
  | "detector"
  | "yolo"
  | "template"
  | "match";

export interface BoxModel {
  id: number;
  role: BoxRole;
  box: BoxRect;
  source: BoxSource;
  /** local 框跨提议刷新保留；proposal 框可重建 */
  origin: BoxOrigin;
  reviewed?: boolean;
  /** 仅 prompt */
  order?: number;
  /** 仅 glyph */
  target_order?: number;
  angle?: number;
  char?: string;
}

/** normalizeBox 的输出：保存/导入时可能还没有 UI id。 */
export type EditableBox = Omit<BoxModel, "id"> & { id?: number };

export interface ProposalBox {
  box: BoxRect;
  order?: number;
  angle?: number;
  score?: number;
  source?: string;
}

export interface ProposalTarget {
  order: number;
  box: BoxRect;
  angle?: number;
  score?: number;
  source?: string;
}

export interface ProposalResponse {
  photo_start?: number;
  detector_model?: string | null;
  prompt_boxes?: ProposalBox[];
  target_boxes?: ProposalTarget[];
  glyph_boxes?: ProposalBox[];
}

export interface PersistedBox {
  role: BoxRole;
  box: BoxRect;
  source: string;
  reviewed?: boolean;
  order?: number;
  target_order?: number;
  angle?: number;
  char?: string;
}

function finiteBox(box: unknown): BoxRect | null {
  if (!Array.isArray(box) || box.length !== 4) return null;
  const values = box.map(Number);
  if (!values.every(Number.isFinite)) return null;
  return [values[0], values[1], values[2], values[3]];
}

function isRecord(value: unknown): value is Record<string, any> {
  return Boolean(value) && typeof value === "object" && !Array.isArray(value);
}

/**
 * 把 API/历史数据规范化为带来源标记的 BoxModel。
 */
export function normalizeBox(
  raw: unknown,
  options: { origin?: BoxOrigin } = {},
): EditableBox | null {
  if (!isRecord(raw)) return null;
  const box = finiteBox(raw.box);
  if (!box) return null;
  const role: BoxRole = raw.role === "prompt" ? "prompt" : "glyph";
  const origin: BoxOrigin =
    (options.origin || raw.origin) === "proposal" ? "proposal" : "local";
  const defaultSource: BoxSource =
    role === "prompt" ? "caption" : "detector";
  const result: EditableBox = {
    ...(raw.id != null && Number.isFinite(Number(raw.id))
      ? { id: Number(raw.id) }
      : {}),
    role,
    box,
    source: String(raw.source || defaultSource).slice(0, 16) as BoxSource,
    origin,
    ...(raw.reviewed ? { reviewed: true } : {}),
  };
  if (role === "prompt") {
    if (raw.order != null && Number.isFinite(Number(raw.order))) {
      result.order = Number(raw.order);
    }
  } else {
    if (raw.target_order != null && Number.isFinite(Number(raw.target_order))) {
      result.target_order = Number(raw.target_order);
    }
    if (raw.angle != null && Number.isFinite(Number(raw.angle))) {
      result.angle = Number(raw.angle);
    }
  }
  if (raw.char) result.char = String(raw.char).slice(0, 8);
  return result;
}

/**
 * 转换为后端保存 schema，去掉 UI 专用字段 id/origin。
 */
export function serializeBox(box: EditableBox): PersistedBox {
  const result: PersistedBox = {
    role: box.role,
    box: [...box.box] as BoxRect,
    source: box.source,
  };
  if (box.reviewed) result.reviewed = true;
  if (box.role === "prompt" && box.order != null) result.order = box.order;
  if (box.role === "glyph") {
    if (box.target_order != null) result.target_order = box.target_order;
    if (box.angle != null) result.angle = box.angle;
  }
  if (box.char) result.char = box.char;
  return result;
}

export function serializeBoxes(boxes: EditableBox[]): PersistedBox[] {
  return (boxes || []).map(serializeBox);
}

export function normalizeProposalTarget(item: unknown): ProposalTarget | null {
  if (!isRecord(item)) return null;
  const box = finiteBox(item.box);
  if (!box) return null;
  const order = Number(item.order);
  if (!Number.isFinite(order)) return null;
  return {
    order,
    box,
    ...(item.angle != null ? { angle: Number(item.angle) } : {}),
    ...(item.score != null ? { score: Number(item.score) } : {}),
    ...(item.source ? { source: String(item.source).slice(0, 16) } : {}),
  };
}
