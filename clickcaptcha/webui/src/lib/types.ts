// 跨组件共享的数据模型：与后端 JSON schema 和 API 响应保持对齐。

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
  | "match"
  | "residual";
export type SuggestionOutcome = "accepted" | "edited";
export type ProviderMode = "click" | "text";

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

export interface PointConflict {
  points: number[];
  reason: "overlap" | "occupies" | "close" | string;
}

export interface TopCandidate {
  index: number;
  score: number;
  box: BoxRect;
  center: Point;
}

export interface DetectResponse {
  points: Point[];
  confidence: number;
  detector_model?: string | null;
  proposal: ProposalResponse;
  point_confidences?: number[];
  point_row_margins?: number[];
  point_assignment_margins?: number[];
  conflicts?: PointConflict[];
  top_candidates?: TopCandidate[][];
  assignments?: number[];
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

export interface ClickSuggestion {
  model: string;
  confidence: number;
  points: Point[];
  boxes: BoxRect[];
  point_confidences?: number[];
  point_margins?: number[];
  conflicts?: PointConflict[];
  top_candidates?: TopCandidate[][];
  assignments?: number[];
  point_outcomes?: Array<"accepted" | "edited">;
}

export interface LabeledTextSuggestion {
  text: string;
  confidence?: number | null;
  margin?: number | null;
  exact?: boolean;
  distance?: number;
}

export interface LabeledEntry {
  provider?: string;
  gateway?: string;
  profile?: string;
  kind?: string;
  label?: string;
  width?: number;
  height?: number;
  image_sha256?: string;
  points?: Point[];
  boxes?: PersistedBox[];
  boxes_source?: string;
  photo_start?: number;
  prompt_chars?: string[];
  reviewed?: boolean;
  verified?: boolean;
  captured_at?: string;
  source?: string;
  suggestion?: string | LabeledTextSuggestion | null;
  suggestion_outcome?: SuggestionOutcome | string;
  suggestion_model?: string;
  suggestion_confidence?: number | null;
  suggestion_points?: Point[];
  suggestion_boxes?: BoxRect[];
  suggestion_point_confidences?: number[];
  suggestion_point_margins?: number[];
  suggestion_point_outcomes?: Array<"accepted" | "edited">;
  [key: string]: unknown;
}

export interface LabeledListResponse {
  entries: LabeledEntry[];
}

export interface PerPointAccuracy {
  order: number;
  accepted: number;
  total: number;
  rate: number | null;
}

export interface ClickGalleryStats {
  accepted: number;
  edited: number;
  assisted: number;
  manual: number;
  rate: number | null;
  points?: PerPointAccuracy[];
}

export interface SaveClickPayload {
  name: string;
  points: Point[];
  boxes: PersistedBox[];
  prompt_chars: string;
  photo_start: number;
  boxes_source: "review" | "auto";
  suggestion?: ClickSuggestion;
}

export interface ProviderState {
  provider: string;
  mode: ProviderMode | string;
  verify?: boolean;
  verify_reason?: string;
  prefetch?: number;
  [key: string]: unknown;
}

export interface LabelerState {
  provider: string;
  mode: ProviderMode | string;
  verify: boolean;
  providers: ProviderState[];
  cooldown?: number;
  [key: string]: unknown;
}

export interface FetchStats {
  date?: string;
  count?: number;
  max?: number;
}

export interface PrefetchStats {
  queue: number;
  labeled_click: number;
  labeled_text: number;
  fetch: FetchStats;
  interval: number;
  prefetch: number;
  calibration: { threshold?: number } | null;
  model_accuracy?: ClickGalleryStats | null;
  paused?: boolean;
  cooldown?: number;
  provider?: string;
}

export interface NextImageResponse {
  name: string;
  image_sha256?: string;
  image: string;
  width: number;
  height: number;
  suggestion?: LabeledTextSuggestion | null;
  verifiable?: boolean;
  verify_expired?: boolean;
  verify_ttl_seconds?: number;
  remaining?: number;
}

export interface BgCleanResponse {
  matched: boolean;
  image: string | null;
  template?: number;
}
