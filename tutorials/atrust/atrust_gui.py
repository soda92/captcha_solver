"""aTrust 点选验证码桌面演示程序（Tkinter）。

用法（在本教程目录执行）：
    python atrust_gui.py

界面会显示验证码图片、期望点击点（绿色）与模型预测点击点（红色），以及预测坐标、
匹配置信度和像素误差。
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

try:
    import tkinter as tk
    from tkinter import filedialog, messagebox
    from PIL import ImageTk

    TK_AVAILABLE = True
except ImportError:  # 某些 Linux 环境需要额外安装 python3-tk
    TK_AVAILABLE = False

HERE = Path(__file__).resolve().parent
TOLERANCE = 15.0


def find_repo_root() -> Path | None:
    """向上查找包含 clickcaptcha/ 代码的仓库根目录。"""
    for candidate in [HERE, *HERE.parents]:
        if (candidate / "clickcaptcha" / "pipeline.py").is_file():
            return candidate
    return None


def locate_assets(repo_root: Path):
    """定位数据集目录和模型目录，优先使用教程目录中的解压资源。"""
    samples_root = HERE / "datasets"
    if not (samples_root / "atrust" / "index.jsonl").is_file():
        samples_root = repo_root / "datasets"
    model_dir = HERE / "models"
    if not (model_dir / "atrust_backgrounds.npz").is_file():
        model_dir = repo_root / "clickcaptcha" / "models"
    detector = model_dir / "atrust_yolo.pt"
    if not detector.is_file():
        detector = model_dir / "atrust_yolo_smoke2.pt"
    return (
        samples_root,
        detector,
        model_dir / "embedder_ft.pt",
        model_dir / "atrust_backgrounds.npz",
    )


class AtrustPredictor:
    """加载 aTrust 流水线资源并执行单张图片求解。"""

    def __init__(self, repo_root: Path):
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))

        from clickcaptcha import backgrounds
        from clickcaptcha.labeler.store import load_index
        from clickcaptcha.pipeline import (
            load_matching_embedder,
            load_yolo,
            solve_image,
        )

        samples_root, detector_path, embedder_path, background_path = locate_assets(
            repo_root
        )
        for label, path in (
            ("数据索引", samples_root / "atrust" / "index.jsonl"),
            ("YOLO 检测器", detector_path),
            ("嵌入模型", embedder_path),
            ("背景模板", background_path),
        ):
            if not path.is_file():
                raise FileNotFoundError(
                    f"未找到{label}：{path}。请先执行 `7z x atrust_assets.7z` 和 `7z x models.7z`。"
                )

        self.samples_root = samples_root
        self.detector = load_yolo(detector_path)
        self.embedder = load_matching_embedder(embedder_path)
        self.background_model = backgrounds.load_background_model(background_path)
        self._solve_image = solve_image
        self.entries = load_index(samples_root, "atrust")
        self.entries_by_path = {
            Path(entry["_file"]).resolve(): entry
            for entry in self.entries
            if entry.get("_file")
        }

    def expected_for(self, image_path):
        entry = self.entries_by_path.get(Path(image_path).resolve())
        if entry is None:
            return None
        return [[int(x), int(y)] for x, y in entry.get("points") or []]

    def predict(self, image_path: Path) -> dict:
        return self._solve_image(
            Path(image_path),
            self.detector,
            conf=0.15,
            imgsz=416,
            device="cpu",
            background_model=self.background_model,
            embedder=self.embedder,
        )


def draw_overlay(
    image_path: Path,
    expected: list[list[int]] | None,
    predicted: list[list[int]],
    max_width: int = 544,
) -> Image.Image:
    """在图片上绘制期望点击点（绿色圆圈）和预测点击点（红色叉号）。"""
    image = Image.open(image_path).convert("RGB")
    scale = max_width / image.width
    size = (max(1, int(image.width * scale)), max(1, int(image.height * scale)))
    image = image.resize(size, Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.load_default(size=16)
    except TypeError:  # 兼容旧版 Pillow
        font = ImageFont.load_default()

    radius = max(8, int(10 * scale))
    if expected:
        for index, (x, y) in enumerate(expected, 1):
            cx, cy = x * scale, y * scale
            draw.ellipse(
                (cx - radius, cy - radius, cx + radius, cy + radius),
                outline="#00c853",
                width=3,
            )
            draw.text((cx + 6, cy - 18), str(index), fill="#00c853", font=font)

    for index, (x, y) in enumerate(predicted, 1):
        cx, cy = x * scale, y * scale
        span = max(5, int(6 * scale))
        draw.line((cx - span, cy - span, cx + span, cy + span), fill="#ff1744", width=3)
        draw.line((cx - span, cy + span, cx + span, cy - span), fill="#ff1744", width=3)
        draw.text((cx - 16, cy + 8), str(index), fill="#ff1744", font=font)
    return image


class AtrustGui:
    """Tkinter 界面：选择或随机抽取样本，展示坐标预测和误差。"""

    def __init__(self, root):
        self.root = root
        self.root.title("aTrust 点选验证码识别演示")
        self.root.geometry("620x760")
        self.predictor = None
        self.model_error = None
        self.photo = None

        repo_root = find_repo_root()
        if repo_root is None:
            self.model_error = (
                "未找到仓库中的 clickcaptcha/ 代码，请保留仓库目录结构运行"
            )
        else:
            try:
                self.predictor = AtrustPredictor(repo_root)
            except Exception as exc:  # 保留界面可打开，并提示具体错误
                self.model_error = str(exc)

        self._build_widgets()

    def _build_widgets(self):
        tk.Label(
            self.root,
            text="aTrust 点选验证码识别演示",
            font=("Microsoft YaHei", 16, "bold"),
            pady=10,
        ).pack()

        self.status_label = tk.Label(
            self.root,
            text=self.model_error or "绿色圆圈=期望点击点，红色叉号=预测点击点",
            fg="#c01c28" if self.model_error else "#555555",
            wraplength=580,
        )
        self.status_label.pack(pady=(0, 6))

        buttons = tk.Frame(self.root)
        buttons.pack(pady=4)
        tk.Button(
            buttons, text="选择图片并识别", width=18, command=self.choose_file
        ).pack(side=tk.LEFT, padx=6)
        tk.Button(
            buttons, text="随机测试一张", width=18, command=self.random_sample
        ).pack(side=tk.LEFT, padx=6)

        image_frame = tk.LabelFrame(self.root, text="验证码与点击点", padx=8, pady=8)
        image_frame.pack(fill=tk.X, padx=16, pady=6)
        self.image_label = tk.Label(image_frame, text="尚未选择图片")
        self.image_label.pack()

        result_frame = tk.LabelFrame(self.root, text="预测结果", padx=8, pady=8)
        result_frame.pack(fill=tk.X, padx=16, pady=6)
        self.coords_label = tk.Label(
            result_frame,
            text="预测坐标：----",
            font=("Consolas", 13, "bold"),
            fg="#1a5fb4",
            justify=tk.LEFT,
            wraplength=560,
        )
        self.coords_label.pack(pady=4)
        self.confidence_label = tk.Label(result_frame, text="匹配置信度：--")
        self.confidence_label.pack()
        self.expected_label = tk.Label(result_frame, text="")
        self.expected_label.pack(pady=(4, 0))

    def _predict(self, image_path: Path):
        if self.predictor is None:
            messagebox.showerror("无法运行", self.model_error or "模型未加载")
            return
        try:
            result = self.predictor.predict(image_path)
        except Exception as exc:
            messagebox.showerror("识别失败", str(exc))
            return

        predicted = result["coordinates"]
        expected = self.predictor.expected_for(image_path)
        overlay = draw_overlay(image_path, expected, predicted)
        self.photo = ImageTk.PhotoImage(overlay)
        self.image_label.config(image=self.photo, text="")

        coords_text = "  ".join(
            f"{index}:({x}, {y})" for index, (x, y) in enumerate(predicted, 1)
        )
        self.coords_label.config(text=f"预测坐标：{coords_text}")
        self.confidence_label.config(text=f"匹配置信度：{result['confidence']:.3f}")

        if not expected:
            self.expected_label.config(
                text="该文件不在标注索引中，无法比较期望坐标", fg="#555555"
            )
        else:
            distances = [
                math.hypot(p[0] - q[0], p[1] - q[1])
                for p, q in zip(predicted, expected)
            ]
            exact = all(distance <= TOLERANCE for distance in distances)
            status = "✓ 全部命中" if exact else "✗ 存在偏差"
            color = "#1b7f37" if exact else "#c01c28"
            self.expected_label.config(
                text=(
                    f"期望坐标：{expected}    "
                    f"最大误差：{max(distances):.1f}px    {status}"
                ),
                fg=color,
            )

    def choose_file(self):
        filename = filedialog.askopenfilename(
            title="选择 aTrust 验证码图片",
            filetypes=[
                ("图片文件", "*.png *.jpg *.jpeg"),
                ("所有文件", "*.*"),
            ],
        )
        if filename:
            self._predict(Path(filename))

    def random_sample(self):
        if self.predictor is None:
            messagebox.showerror("无法运行", self.model_error or "模型未加载")
            return
        if not self.predictor.entries:
            messagebox.showwarning("没有数据", "未找到可用的 aTrust 样本")
            return
        entry = random.choice(self.predictor.entries)
        self._predict(Path(entry["_file"]))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="aTrust 点选验证码桌面演示")
    parser.add_argument(
        "--image", type=Path, default=None, help="启动后直接识别指定图片"
    )
    args = parser.parse_args(argv)

    if not TK_AVAILABLE:
        print(
            "当前 Python 环境缺少 Tkinter。\n"
            "Ubuntu/Debian 可安装：sudo apt install python3-tk\n"
            "然后重新运行：python atrust_gui.py"
        )
        return 1

    root = tk.Tk()
    gui = AtrustGui(root)
    if args.image is not None:
        root.after(100, lambda: gui._predict(args.image))
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
