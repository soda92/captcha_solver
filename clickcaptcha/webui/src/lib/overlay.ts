// 图像叠加层几何辅助：统一处理图像尺寸回退与鼠标坐标到图像像素坐标的换算。

import type { LabeledEntry } from "./types.ts";

export interface ImageSize {
  w: number;
  h: number;
}

export interface NaturalPoint {
  x: number;
  y: number;
  localX: number;
  localY: number;
}

export const FALLBACK_IMAGE_SIZE: ImageSize = { w: 272, h: 192 };

export function fallbackImageSize(
  entry: Partial<LabeledEntry> | null | undefined,
): ImageSize {
  return {
    w: Number(entry?.width) || FALLBACK_IMAGE_SIZE.w,
    h: Number(entry?.height) || FALLBACK_IMAGE_SIZE.h,
  };
}

export function imageNaturalSize(
  image: Pick<HTMLImageElement, "naturalWidth" | "naturalHeight"> | null | undefined,
): ImageSize | null {
  if (!image?.naturalWidth || !image?.naturalHeight) return null;
  return { w: image.naturalWidth, h: image.naturalHeight };
}

export function naturalPointFromEvent(
  event: { clientX: number; clientY: number },
  imgEl: HTMLElement | null,
  natural: ImageSize,
): NaturalPoint | null {
  if (!imgEl || !natural.w || !natural.h) return null;
  const rect = imgEl.getBoundingClientRect();
  if (!rect.width || !rect.height) return null;
  const localX = event.clientX - rect.left;
  const localY = event.clientY - rect.top;
  return {
    x: Math.max(
      0,
      Math.min(natural.w - 1, Math.round((localX * natural.w) / rect.width)),
    ),
    y: Math.max(
      0,
      Math.min(natural.h - 1, Math.round((localY * natural.h) / rect.height)),
    ),
    localX,
    localY,
  };
}
