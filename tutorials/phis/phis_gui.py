"""PHIS 验证码识别桌面演示程序（Tkinter）。

用法（在本教程目录执行）：
    python phis_gui.py
    python phis_gui.py --model path/to/model.onnx

界面会显示原始验证码图片、预处理后的二值图片，以及模型识别结果和置信度。
如果文件名包含 4 位标签（例如 ``W3KY.jpeg``），还会显示识别是否正确。
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
from PIL import Image

try:
    import tkinter as tk
    from tkinter import filedialog, messagebox
    from PIL import ImageTk

    TK_AVAILABLE = True
except ImportError:  # 某些 Linux 环境需要额外安装 python3-tk
    TK_AVAILABLE = False

CHARSET = "23456789ABCDEFGHJKLMNPQRSTUVWXYZ"
BLANK_CHAR = "-"
CLASSES = [BLANK_CHAR] + sorted(CHARSET)
IDX_TO_CHAR = dict(enumerate(CLASSES))
HERE = Path(__file__).resolve().parent
DEFAULT_MODEL = HERE / "model.onnx"


class ImgUtil:
    """把任意尺寸的验证码图片转换为固定 100×32 的灰度图。"""

    def __init__(self, img_size=(100, 32)):
        self.img_size = img_size  # (宽, 高)

    def preprocess(self, img_path):
        # 1. 转成灰度图。
        if hasattr(img_path, "read"):
            img = Image.open(img_path).convert("L")
        else:
            img = Image.open(str(img_path)).convert("L")

        # 2. 基于直方图估计背景亮度，再进行二值化。
        hist = img.histogram()
        bg_color = hist.index(max(hist))
        threshold = max(bg_color - 10, 50)
        img = img.point(lambda p: 255 if p > threshold else 0)

        # 3. 保持宽高比缩放到目标高度。
        target_w, target_h = self.img_size
        width, height = img.size
        scale = target_h / height
        new_w = int(width * scale)
        img = img.resize((new_w, target_h), Image.Resampling.NEAREST)

        # 4. 居中放置到固定尺寸的白色画布。
        canvas = Image.new("L", (target_w, target_h), 255)
        if new_w > target_w:
            img = img.resize((target_w, target_h), Image.Resampling.NEAREST)
            canvas.paste(img, (0, 0))
        else:
            x_pad = (target_w - new_w) // 2
            canvas.paste(img, (x_pad, 0))
        return canvas


def decode_ctc(log_probs, blank=0):
    """贪心 CTC 解码，返回 (文本, 置信度)。"""
    scores = np.asarray(log_probs, dtype=np.float64)
    if scores.ndim == 3:
        scores = scores[:, 0, :]
    indices = scores.argmax(axis=1)

    chars = []
    confidences = []
    previous = blank
    for step, index in enumerate(indices):
        index = int(index)
        if index != blank and index != previous:
            chars.append(IDX_TO_CHAR[index])
            confidences.append(float(np.exp(scores[step, index])))
        previous = index

    if not confidences:
        return "", 0.0
    return "".join(chars), max(0.0, min(1.0, min(confidences)))


class CaptchaPredictor:
    """加载 ONNX 模型并执行单张验证码识别。"""

    def __init__(self, model_path: Path):
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(
                f"未找到模型文件：{model_path}。请先运行 Notebook 完成训练和导出。"
            )
        import onnxruntime as ort

        self.util = ImgUtil()
        self.session = ort.InferenceSession(str(model_path))
        self.input_name = self.session.get_inputs()[0].name

    def predict(self, image_path):
        processed = self.util.preprocess(image_path)
        array = np.asarray(processed, dtype=np.float32) / 255.0
        array = array.reshape(1, 1, 32, 100)
        output = self.session.run(None, {self.input_name: array})[0]
        return decode_ctc(output)


def find_data_dir() -> Path:
    """优先使用教程目录下的 raw_captchas，其次向上查找仓库根目录。"""
    for candidate in [HERE, *HERE.parents]:
        data_dir = candidate / "raw_captchas"
        if data_dir.is_dir():
            return data_dir
    return HERE / "raw_captchas"


def expected_label(image_path) -> str | None:
    """如果文件名包含有效的 4 位标签，则返回该标签。"""
    label = Path(image_path).stem.split("_")[0].upper()
    if len(label) == 4 and all(char in CHARSET for char in label):
        return label
    return None


def resize_for_display(image: Image.Image, max_width: int = 420) -> Image.Image:
    """把验证码图片放大到便于观看的尺寸，使用最近邻保持像素边缘清晰。"""
    scale = max_width / image.width
    size = (max(1, int(image.width * scale)), max(1, int(image.height * scale)))
    return image.resize(size, Image.Resampling.NEAREST)


class PhisGui:
    """Tkinter 界面：选择或随机抽取图片，展示图片、预测结果与置信度。"""

    def __init__(self, root, model_path: Path):
        self.root = root
        self.root.title("PHIS 验证码识别演示")
        self.root.geometry("520x640")
        self.model_path = Path(model_path)
        self.predictor = None
        self.model_error = None
        self.original_photo = None
        self.processed_photo = None

        try:
            self.predictor = CaptchaPredictor(self.model_path)
        except Exception as exc:  # 保留界面可打开，并提示缺少模型的原因
            self.model_error = str(exc)

        self._build_widgets()

    def _build_widgets(self):
        title = tk.Label(
            self.root,
            text="PHIS 验证码识别演示",
            font=("Microsoft YaHei", 16, "bold"),
            pady=10,
        )
        title.pack()

        self.status_label = tk.Label(
            self.root,
            text=f"模型：{self.model_path.name}",
            fg="#555555",
            wraplength=480,
        )
        self.status_label.pack(pady=(0, 6))

        buttons = tk.Frame(self.root)
        buttons.pack(pady=4)
        tk.Button(
            buttons,
            text="选择图片并识别",
            width=18,
            command=self.choose_file,
        ).pack(side=tk.LEFT, padx=6)
        tk.Button(
            buttons,
            text="随机测试一张",
            width=18,
            command=self.random_sample,
        ).pack(side=tk.LEFT, padx=6)

        original_frame = tk.LabelFrame(self.root, text="原始图片", padx=8, pady=8)
        original_frame.pack(fill=tk.X, padx=16, pady=6)
        self.original_label = tk.Label(original_frame, text="尚未选择图片")
        self.original_label.pack()

        processed_frame = tk.LabelFrame(
            self.root, text="预处理结果（100×32）", padx=8, pady=8
        )
        processed_frame.pack(fill=tk.X, padx=16, pady=6)
        self.processed_label = tk.Label(processed_frame, text="尚未选择图片")
        self.processed_label.pack()

        result_frame = tk.LabelFrame(self.root, text="识别结果", padx=8, pady=8)
        result_frame.pack(fill=tk.X, padx=16, pady=6)
        self.result_label = tk.Label(
            result_frame,
            text="----",
            font=("Consolas", 28, "bold"),
            fg="#1a5fb4",
            pady=4,
        )
        self.result_label.pack()
        self.confidence_label = tk.Label(result_frame, text="置信度：--%")
        self.confidence_label.pack()
        self.expected_label = tk.Label(result_frame, text="")
        self.expected_label.pack(pady=(4, 0))

        if self.model_error:
            self.status_label.config(text=self.model_error, fg="#c01c28")

    def _show_image(self, image_path: Path):
        original = Image.open(image_path).convert("RGB")
        processed = ImgUtil().preprocess(image_path)
        self.original_photo = ImageTk.PhotoImage(resize_for_display(original, 420))
        self.processed_photo = ImageTk.PhotoImage(
            resize_for_display(processed.convert("RGB"), 420)
        )
        self.original_label.config(image=self.original_photo, text="")
        self.processed_label.config(image=self.processed_photo, text="")

    def _predict(self, image_path: Path):
        if self.predictor is None:
            messagebox.showerror("模型未加载", self.model_error or "无法加载模型")
            return
        try:
            self._show_image(image_path)
            text, confidence = self.predictor.predict(image_path)
        except Exception as exc:  # 显示可读的错误，而不是让界面崩溃
            messagebox.showerror("识别失败", str(exc))
            return

        self.status_label.config(
            text=f"模型：{self.model_path.name}    图片：{image_path.name}",
            fg="#555555",
        )
        self.result_label.config(text=text or "(空)")
        self.confidence_label.config(text=f"置信度：{confidence * 100:.1f}%")

        expected = expected_label(image_path)
        if expected is None:
            self.expected_label.config(text="文件名中没有 4 位标准标签", fg="#555555")
        elif text == expected:
            self.expected_label.config(text=f"期望：{expected}    ✓ 正确", fg="#1b7f37")
        else:
            self.expected_label.config(text=f"期望：{expected}    ✗ 错误", fg="#c01c28")

    def choose_file(self):
        filename = filedialog.askopenfilename(
            title="选择验证码图片",
            filetypes=[
                ("图片文件", "*.jpeg *.jpg *.png"),
                ("所有文件", "*.*"),
            ],
        )
        if filename:
            self._predict(Path(filename))

    def random_sample(self):
        data_dir = find_data_dir()
        files = sorted(data_dir.glob("*.jpeg")) + sorted(data_dir.glob("*.png"))
        if not files:
            messagebox.showwarning(
                "没有数据",
                f"在 {data_dir} 中没有找到图片，请先解压 raw_captchas.7z。",
            )
            return
        self._predict(random.choice(files))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="PHIS 验证码识别桌面演示")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args(argv)

    if not TK_AVAILABLE:
        print(
            "当前 Python 环境缺少 Tkinter。\n"
            "Ubuntu/Debian 可安装：sudo apt install python3-tk\n"
            "然后重新运行：python phis_gui.py"
        )
        return 1

    root = tk.Tk()
    PhisGui(root, args.model)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
