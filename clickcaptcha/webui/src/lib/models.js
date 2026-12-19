// 前端框/点数据模型与 API 边界转换；组件内只使用统一的 BoxModel。

/**
 * @typedef {[number, number, number, number]} BoxRect
 * @typedef {[number, number]} Point
 * @typedef {'prompt' | 'glyph'} BoxRole
 * @typedef {'local' | 'proposal'} BoxOrigin
 * @typedef {'caption' | 'manual' | 'detector' | 'yolo' | 'template' | 'match'} BoxSource
 */

/**
 * @typedef {Object} BoxModel
 * @property {number} id
 * @property {BoxRole} role
 * @property {BoxRect} box
 * @property {BoxSource} source
 * @property {BoxOrigin} origin  // local 框跨提议刷新保留；proposal 框可重建
 * @property {boolean} [reviewed]
 * @property {number} [order]        // 仅 prompt
 * @property {number} [target_order] // 仅 glyph
 * @property {number} [angle]        // 仅 glyph
 * @property {string} [char]
 */

/**
 * @typedef {Object} ProposalBox
 * @property {BoxRect} box
 * @property {number} [order]
 * @property {number} [angle]
 * @property {number} [score]
 * @property {string} [source]
 */

/**
 * @typedef {Object} ProposalTarget
 * @property {number} order
 * @property {BoxRect} box
 * @property {number} [angle]
 * @property {number} [score]
 * @property {string} [source]
 */

/**
 * @typedef {Object} ProposalResponse
 * @property {number} [photo_start]
 * @property {ProposalBox[]} [prompt_boxes]
 * @property {ProposalTarget[]} [target_boxes]
 * @property {ProposalBox[]} [glyph_boxes]
 */

function finiteBox(box) {
  if (!Array.isArray(box) || box.length !== 4) return null;
  const values = box.map(Number);
  return values.every(Number.isFinite) ? values : null;
}

/**
 * 把 API/历史数据规范化为带来源标记的 BoxModel。
 * @param {Record<string, any>} raw
 * @param {{ origin?: BoxOrigin }} [options]
 * @returns {BoxModel | null}
 */
export function normalizeBox(raw, options = {}) {
  if (!raw || typeof raw !== "object") return null;
  const box = finiteBox(raw.box);
  if (!box) return null;
  const role = raw.role === "prompt" ? "prompt" : "glyph";
  const origin =
    (options.origin || raw.origin) === "proposal" ? "proposal" : "local";
  const defaultSource =
    role === "prompt" ? "caption" : origin === "manual" ? "manual" : "detector";
  const result = {
    ...(raw.id != null ? { id: Number(raw.id) } : {}),
    role,
    box,
    source: String(raw.source || defaultSource).slice(0, 16),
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
 * @param {BoxModel} box
 */
export function serializeBox(box) {
  const result = {
    role: box.role,
    box: [...box.box],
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

/** @param {BoxModel[]} boxes */
export function serializeBoxes(boxes) {
  return (boxes || []).map(serializeBox);
}

/**
 * @param {ProposalTarget} item
 * @returns {ProposalTarget | null}
 */
export function normalizeProposalTarget(item) {
  if (!item || typeof item !== "object") return null;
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
