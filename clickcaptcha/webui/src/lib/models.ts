// 前端框/点数据模型与 API 边界转换；组件内只使用统一的 BoxModel。
import type {
  BoxOrigin,
  BoxRect,
  BoxRole,
  BoxSource,
  ClickGalleryStats,
  ClickSuggestion,
  DetectResponse,
  EditableBox,
  LabeledEntry,
  PersistedBox,
  Point,
  ProposalBox,
  ProposalResponse,
  ProposalTarget,
} from "./types.ts";

export type {
  BoxOrigin,
  BoxRect,
  BoxRole,
  BoxSource,
  BoxModel,
  ClickGalleryStats,
  ClickSuggestion,
  DetectResponse,
  EditableBox,
  LabeledEntry,
  PersistedBox,
  Point,
  PointConflict,
  ProposalBox,
  ProposalResponse,
  ProposalTarget,
  SuggestionOutcome,
  TopCandidate,
} from "./types.ts";

/** 从 /api/detect 的响应生成待保存的模型建议。 */
export function suggestionFromDetect(
  data: DetectResponse,
  fallbackModel = "",
): ClickSuggestion | null {
  const boxes = (data.proposal?.target_boxes || [])
    .slice()
    .sort((a, b) => Number(a.order) - Number(b.order))
    .map((item) => item.box)
    .filter((box): box is BoxRect => Array.isArray(box) && box.length === 4);
  if (boxes.length !== 3) return null;
  const points = (data.points || [])
    .slice(0, 3)
    .map(
      (point) =>
        [Number(point[0]), Number(point[1])] as Point,
    )
    .filter(
      (point) => Number.isFinite(point[0]) && Number.isFinite(point[1]),
    );
  if (points.length !== 3) return null;
  return {
    model: data.detector_model || fallbackModel,
    confidence: Number(data.confidence ?? 0),
    points,
    boxes,
    point_confidences: data.point_confidences || [],
    point_margins:
      data.point_assignment_margins || data.point_row_margins || [],
    conflicts: data.conflicts || [],
    top_candidates: data.top_candidates || [],
    assignments: data.assignments || [],
  };
}

export type ConfidenceLevel = "low" | "medium" | "high";

/** 根据分数和分配 margin 给每个点分级；冲突/low margin 优先标红或标黄。 */
export function pointConfidenceLevel(
  confidence: number | null | undefined,
  margin: number | null | undefined,
  conflicted = false,
): ConfidenceLevel {
  if (conflicted) return "low";
  if (margin != null && Number.isFinite(margin)) {
    if (margin < 0.04) return "low";
    if (margin < 0.1) return "medium";
    return "high";
  }
  if (confidence != null && Number.isFinite(confidence)) {
    if (confidence < 0.45) return "low";
    if (confidence < 0.6) return "medium";
    return "high";
  }
  return "medium";
}

/** 汇总 Gallery 中模型辅助保存的接受 / 修改 / 手动数量。 */
export function summarizeClickGallery(
  entries: LabeledEntry[],
): ClickGalleryStats {
  let accepted = 0;
  let edited = 0;
  let clickTotal = 0;
  for (const entry of entries) {
    if (entry.kind && entry.kind !== "click") continue;
    clickTotal += 1;
    if (entry.suggestion_outcome === "accepted") accepted += 1;
    else if (entry.suggestion_outcome === "edited") edited += 1;
  }
  const assisted = accepted + edited;
  const manual = Math.max(0, clickTotal - assisted);
  return {
    accepted,
    edited,
    assisted,
    manual,
    rate: assisted ? accepted / assisted : null,
  };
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
