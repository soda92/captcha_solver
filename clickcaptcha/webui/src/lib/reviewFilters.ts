// Review 页筛选与“未复核”判断的纯函数，便于组件外部复用和单测。

import type { LabeledEntry } from "./types.ts";

export const REVIEW_FILTERS = [
  "all",
  "verified",
  "unverified",
  "missing-boxes",
  "auto-boxes",
  "reviewed-boxes",
  "unreviewed-boxes",
] as const;

export type ReviewFilter = (typeof REVIEW_FILTERS)[number];

export function isReviewFilter(value: string | null | undefined): value is ReviewFilter {
  return Boolean(value && (REVIEW_FILTERS as readonly string[]).includes(value));
}

function boxStats(entry: LabeledEntry) {
  const boxes = entry.boxes || [];
  const points = entry.points || [];
  return {
    boxes,
    points,
    prompts: boxes.filter((box) => box.role === "prompt").length,
    targets: boxes.filter((box) => box.target_order != null).length,
  };
}

export function matchesReviewFilter(
  entry: LabeledEntry,
  filter: ReviewFilter,
): boolean {
  if (filter === "all") return true;
  if (filter === "verified") return Boolean(entry.verified);
  if (filter === "unverified") return !entry.verified;
  const { boxes, points, prompts, targets } = boxStats(entry);
  if (filter === "missing-boxes") {
    return (
      !boxes.length ||
      ((entry.kind || "click") === "click" &&
        (prompts < points.length || targets < points.length))
    );
  }
  if (filter === "auto-boxes") return entry.boxes_source === "auto";
  if (filter === "reviewed-boxes") return entry.boxes_source === "review";
  if (filter === "unreviewed-boxes") {
    return boxes.some((box) => !box.reviewed);
  }
  return true;
}

export function filterReviewEntries(
  entries: LabeledEntry[],
  filter: ReviewFilter,
): LabeledEntry[] {
  return (entries || []).filter((entry) => matchesReviewFilter(entry, filter));
}

export function reviewFilterCounts(
  entries: LabeledEntry[],
): Record<string, number> {
  return REVIEW_FILTERS.reduce<Record<string, number>>((counts, value) => {
    counts[value] = filterReviewEntries(entries, value).length;
    return counts;
  }, {});
}

export function hasUnreviewedWork(entry: LabeledEntry): boolean {
  const boxes = entry.boxes || [];
  const points = entry.points || [];
  const prompts = boxes.filter((box) => box.role === "prompt").length;
  const targets = boxes.filter((box) => box.target_order != null).length;
  if ((entry.kind || "click") === "click") {
    if (!boxes.length || prompts < points.length || targets < points.length) {
      return true;
    }
  }
  return boxes.some((box) => !box.reviewed);
}
