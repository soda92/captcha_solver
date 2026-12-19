"""用于评估字形嵌入器的真实标注数据。

使用字幕解析器（末尾三个字形）和点击点：对每张图像，三个字幕字形作为锚点，
围绕点击点的三个图像块则作为它们在场景中的匹配项。该匹配任务刻意设计得规模
虽小但真实——它衡量嵌入向量能否区分这三个目标字符，而无需字形检测器。
"""

from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageChops

from clickcaptcha.labeler.box_suggestions import evaluate_saved_click_suggestion
from clickcaptcha.labeler.config import default_samples
from clickcaptcha.labeler.store import load_index
from clickcaptcha.solver import caption_start, caption_templates

from .matching import three_way_accuracy

SIZE = 32
SCENE_CROP = 44


def _square(image: Image.Image, size: int = SIZE) -> np.ndarray:
    width, height = image.size
    side = max(width, height)
    canvas = Image.new("L", (side, side), 255)
    canvas.paste(image, ((side - width) // 2, (side - height) // 2))
    return (
        np.asarray(canvas.resize((size, size), Image.BILINEAR), dtype=np.float32)
        / 255.0
    )


def _caption_crop(gray: np.ndarray, start: int, box: list[int]) -> np.ndarray:
    x0, y0, x1, y1 = box[0], box[1], box[2], box[3]
    crop = Image.fromarray(gray[start + y0 : start + y1 + 1, x0 : x1 + 1])
    return _square(crop)


def _scene_crop(gray: np.ndarray, point: list[int]) -> np.ndarray:
    x, y = int(point[0]), int(point[1])
    half = SCENE_CROP // 2
    height, width = gray.shape
    x0, x1 = max(0, x - half), min(width, x + half)
    y0, y1 = max(0, y - half), min(height, y + half)
    crop = Image.fromarray(gray[y0:y1, x0:x1])
    return _square(crop)


def _box_crop(gray: np.ndarray, box: list[int]) -> np.ndarray:
    height, width = gray.shape
    x0 = max(0, min(width - 1, int(box[0])))
    y0 = max(0, min(height - 1, int(box[1])))
    x1 = max(x0 + 1, min(width, int(box[2]) + 1))
    y1 = max(y0 + 1, min(height, int(box[3]) + 1))
    return _square(Image.fromarray(gray[y0:y1, x0:x1]))


def load_real_samples(
    samples_root: Path | None = None,
    provider: str = "atrust",
    detector=None,
) -> list[dict]:
    """对每张可用图像返回 [{'name', 'anchors': [32x32], 'scenes': [32x32]}]。"""
    root = samples_root or default_samples()
    samples = []
    for entry in load_index(root, provider):
        if (entry.get("kind") or "click") != "click" or not entry.get("_file"):
            continue
        path = Path(entry["_file"])
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            continue
        outcome, _ = evaluate_saved_click_suggestion(entry)
        edited = outcome == "edited"
        boxes = entry.get("boxes") or []
        prompts = {
            int(box["order"]): box["box"]
            for box in boxes
            if box.get("role") == "prompt" and box.get("order") and box.get("box")
        }
        targets = {
            int(box["target_order"]): box["box"]
            for box in boxes
            if box.get("role") == "glyph" and box.get("target_order") and box.get("box")
        }
        if all(order in prompts for order in (1, 2, 3)) and all(
            order in targets for order in (1, 2, 3)
        ):
            distractors = [
                _box_crop(image, box["box"])
                for box in boxes
                if box.get("role") == "glyph"
                and box.get("target_order") is None
                and box.get("box")
            ]
            samples.append(
                {
                    "name": path.name,
                    "sha": str(entry.get("image_sha256") or ""),
                    "anchors": [_box_crop(image, prompts[i]) for i in (1, 2, 3)],
                    "scenes": [_box_crop(image, targets[i]) for i in (1, 2, 3)],
                    "distractors": distractors,
                    "edited": edited,
                }
            )
            continue
        start = caption_start(image)
        _, glyphs = caption_templates(image, start)
        points = entry.get("points") or []
        if len(glyphs) != 3 or len(points) != 3:
            continue
        centers = []
        if detector is not None:
            from clickcaptcha.detect import detect_glyphs

            centers = detect_glyphs(detector, image, threshold=0.2)
        scenes = []
        for point in points:
            crop_point = point
            if centers:
                nearest = min(
                    centers,
                    key=lambda c: (c[0] - point[0]) ** 2 + (c[1] - point[1]) ** 2,
                )
                if (nearest[0] - point[0]) ** 2 + (nearest[1] - point[1]) ** 2 <= 25**2:
                    crop_point = [nearest[0], nearest[1]]
            scenes.append(_scene_crop(image, crop_point))
        samples.append(
            {
                "name": path.name,
                "sha": str(entry.get("image_sha256") or ""),
                "anchors": [_caption_crop(image, start, box) for box in glyphs],
                "scenes": scenes,
                "distractors": [],
                "edited": edited,
            }
        )
    return samples


def pixel_baseline(sample: dict) -> tuple[float, float]:
    """同一三向任务上的原始像素余弦基线。"""
    anchors = np.stack([a.reshape(-1) for a in sample["anchors"]])
    scenes = np.stack([s.reshape(-1) for s in sample["scenes"]])
    anchors = anchors / (np.linalg.norm(anchors, axis=1, keepdims=True) + 1e-8)
    scenes = scenes / (np.linalg.norm(scenes, axis=1, keepdims=True) + 1e-8)
    return three_way_accuracy(anchors, scenes)


class RealPairs:
    """从已标注图像中采样的增强三元组。

    锚点：字幕字形（略微旋转/模糊）。
    正样本：该字形对应的被点击场景图像块，经过平移/缩放/对比度调整，
    以模拟点击位置和渲染差异。
    负样本：同一图像中的另一个目标字形，或另一张图像中的随机场景图像块。
    """

    def __init__(
        self,
        samples: list[dict],
        seed: int = 0,
        backgrounds: list[np.ndarray] | None = None,
        background_prob: float = 0.0,
        curve_aug: bool = False,
        hard_negative_prob: float = 0.0,
        sample_weights: list[float] | None = None,
    ):
        self.samples = samples
        self.backgrounds = backgrounds or []
        self.background_prob = background_prob
        self.curve_aug = bool(curve_aug)
        self.hard_negative_prob = float(hard_negative_prob)
        self.sample_weights = sample_weights
        self.hard_negatives: dict[tuple[int, int], tuple[str, int]] = {}
        self.rng = random.Random(seed)

    def _curve_warp(self, array: np.ndarray) -> np.ndarray:
        """对场景字形施加轻微的非线性弯曲/错切，模拟验证码扭曲。"""
        height, width = array.shape[:2]
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        amplitude = self.rng.uniform(0.8, 2.5)
        phase_x = self.rng.uniform(-np.pi, np.pi)
        phase_y = self.rng.uniform(-np.pi, np.pi)
        dx = amplitude * np.sin(
            np.pi * yy / max(1, height - 1) + phase_x
        )
        dy = 0.4 * amplitude * np.sin(
            np.pi * xx / max(1, width - 1) + phase_y
        )
        shear = self.rng.uniform(-0.12, 0.12)
        dx = dx + shear * (yy - (height - 1) / 2.0)
        return cv2.remap(
            array,
            xx + dx,
            yy + dy,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

    def _augment(self, patch: np.ndarray, scene: bool) -> np.ndarray:
        image = Image.fromarray((patch * 255).astype(np.uint8))
        if scene:
            angle = self.rng.uniform(-15, 15)
            image = image.rotate(angle, resample=Image.BICUBIC, fillcolor=0)
            image = ImageChops.offset(
                image, self.rng.randint(-6, 6), self.rng.randint(-6, 6)
            )
            scale = self.rng.uniform(0.9, 1.12)
            size = max(8, int(32 * scale))
            image = image.resize((size, size), Image.BILINEAR).resize(
                (32, 32), Image.BILINEAR
            )
            array = np.asarray(image, dtype=np.float32)
            array = array * self.rng.uniform(0.85, 1.15) + self.rng.uniform(-15, 15)
            if self.curve_aug and self.rng.random() < 0.5:
                array = self._curve_warp(array)
        else:
            angle = self.rng.uniform(-4, 4)
            image = image.rotate(angle, resample=Image.BICUBIC, fillcolor=255)
            array = np.asarray(image, dtype=np.float32)
        return np.clip(array, 0, 255) / 255.0

    def refresh_hard_negatives(self, model) -> None:
        """用当前 embedder 为每个样本挑选同一图中最相似的目标字形作为困难负样本。"""
        if not hasattr(model, "__call__"):
            return
        import torch

        was_training = bool(getattr(model, "training", False))
        model.eval()
        with torch.no_grad():
            for sample_index, sample in enumerate(self.samples):
                anchors = torch.from_numpy(
                    np.stack([item[None, :, :] for item in sample["anchors"]])
                ).float()
                scenes = torch.from_numpy(
                    np.stack([item[None, :, :] for item in sample["scenes"]])
                ).float()
                anchor_emb = model(anchors)
                scene_emb = model(scenes)
                distractors = sample.get("distractors") or []
                distractor_emb = None
                if distractors:
                    distractor_tensor = torch.from_numpy(
                        np.stack([item[None, :, :] for item in distractors])
                    ).float()
                    distractor_emb = model(distractor_tensor)
                for index in range(len(sample["scenes"])):
                    candidates: list[tuple[str, int, torch.Tensor]] = []
                    for other in range(len(sample["scenes"])):
                        if other != index:
                            candidates.append(("scene", other, scene_emb[other]))
                    if distractor_emb is not None:
                        for other in range(len(distractors)):
                            candidates.append(
                                ("distractor", other, distractor_emb[other])
                            )
                    if not candidates:
                        continue
                    prompt_emb = anchor_emb[index]
                    hardest = max(
                        candidates,
                        key=lambda item: float((prompt_emb * item[2]).sum()),
                    )
                    self.hard_negatives[(sample_index, index)] = (
                        hardest[0],
                        hardest[1],
                    )
        if was_training:
            model.train()

    def _sample_index(self) -> int:
        if (
            self.sample_weights
            and len(self.sample_weights) == len(self.samples)
            and any(weight != 1.0 for weight in self.sample_weights)
        ):
            return self.rng.choices(
                range(len(self.samples)), weights=self.sample_weights, k=1
            )[0]
        return self.rng.randrange(len(self.samples))

    def triplet(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        sample_index = self._sample_index()
        sample = self.samples[sample_index]
        index = self.rng.randrange(3)
        anchor = self._augment(sample["anchors"][index], scene=False)
        positive = self._augment(sample["scenes"][index], scene=True)
        candidates = [sample["scenes"][j] for j in range(3) if j != index]
        if self.rng.random() < 0.5:
            other = self.rng.choice(self.samples)
            candidates.append(other["scenes"][self.rng.randrange(3)])
        if self.backgrounds and self.rng.random() < self.background_prob:
            # 让嵌入模型学会普通照片纹理不是字形。
            negative_patch = self.rng.choice(self.backgrounds)
        elif (
            self.hard_negative_prob > 0
            and self.rng.random() < self.hard_negative_prob
            and (sample_index, index) in self.hard_negatives
        ):
            kind, negative_index = self.hard_negatives[(sample_index, index)]
            if kind == "distractor":
                negative_patch = (sample.get("distractors") or [])[negative_index]
            else:
                negative_patch = sample["scenes"][negative_index]
        else:
            negative_patch = self.rng.choice(candidates)
        negative = self._augment(negative_patch, scene=True)
        return anchor, positive, negative
