import numpy as np
from PIL import Image
import onnxruntime as ort
import os
import sys
import io

MODEL_BYTES = None
VOCAB_TYPE = "alphanumeric"


def decode_ctc(log_probs, idx_to_char, blank=0):
    """贪心 CTC 解码；置信度取已输出字符中最弱的那个概率。"""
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
            chars.append(idx_to_char[index])
            confidences.append(float(np.exp(scores[step, index])))
        previous = index
    if not confidences:
        return "", 0.0
    return "".join(chars), max(0.0, min(1.0, min(confidences)))


class ImgUtil:
    def __init__(self, img_size=(100, 32)):
        self.img_size = img_size  # (宽, 高)

    def preprocess(self, img_source):
        """
        对图像做标准化处理：灰度化 -> 自适应阈值 -> 缩放（保持宽高比）。
        """
        img = Image.open(img_source).convert("L")

        # 自适应阈值
        hist = img.histogram()
        bg_color = hist.index(max(hist))
        threshold = max(bg_color - 10, 50)

        img = img.point(lambda p: 255 if p > threshold else 0)

        # 保持宽高比缩放
        target_w, target_h = self.img_size
        w, h = img.size

        # 缩放到固定高度
        scale = target_h / h
        new_w = int(w * scale)
        new_h = target_h

        img = img.resize((new_w, new_h), Image.Resampling.NEAREST)

        # 创建画布
        new_img = Image.new("L", (target_w, target_h), 255)  # 白色背景

        # 粘贴（居中）
        if new_w > target_w:
            img = img.resize((target_w, target_h), Image.Resampling.NEAREST)
            new_img.paste(img, (0, 0))
        else:
            x_pad = (target_w - new_w) // 2
            new_img.paste(img, (x_pad, 0))

        return new_img


class ONNXSolver:
    def __init__(self, model_source="model.onnx"):
        self.util = ImgUtil()

        # 如果注入了模型字节，则优先使用
        if MODEL_BYTES is not None:
            model_source = MODEL_BYTES

        # 根据注入的类型选择词表
        if VOCAB_TYPE == "math":
            self.chars = sorted("012345678+-=?")
        else:
            self.chars = sorted("23456789ABCDEFGHJKLMNPQRSTUVWXYZ")

        self.classes = ["-"] + self.chars
        self.idx_to_char = dict(enumerate(self.classes))

        try:
            self.ort_session = ort.InferenceSession(model_source)
            self.input_name = self.ort_session.get_inputs()[0].name
        except Exception as e:
            print(f"Error loading model: {e}")
            self.ort_session = None

    def solve_detailed(self, img_source):
        if not self.ort_session:
            return "ERROR_MODEL_NOT_LOADED", 0.0

        # 预处理完整图像（100x32）
        img = self.util.preprocess(img_source)

        # 准备输入
        img_np = np.array(img, dtype=np.float32)
        img_np /= 255.0
        # 形状为 (1, 1, 32, 100)
        img_np = img_np.reshape(1, 1, 32, 100)

        # 推理
        outputs = self.ort_session.run(None, {self.input_name: img_np})
        result_str, confidence = decode_ctc(outputs[0], self.idx_to_char)

        if VOCAB_TYPE == "math":
            try:
                # 清理表达式
                expr = result_str.replace("=", "").replace("?", "")
                # 简单且安全的 eval（只允许 0-9、+、-）
                allowed = set("0123456789+-")
                if all(c in allowed for c in expr):
                    return str(eval(expr)), confidence
            except Exception:
                pass

        return result_str, confidence

    def solve(self, img_source):
        text, _ = self.solve_detailed(img_source)
        return text


def solve(source):
    """
    顶层辅助函数：从路径（str）或字节数据求解验证码。
    """
    if isinstance(source, bytes):
        source = io.BytesIO(source)

    solver = ONNXSolver()
    return solver.solve(source)


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description="Solve a CAPTCHA from stdin.")
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=float(os.environ.get("CAPTCHA_MIN_CONFIDENCE", "0") or 0),
        help="exit non-zero when the weakest character is below this probability "
        "(env: CAPTCHA_MIN_CONFIDENCE, default 0)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help='print {"answer":..., "confidence":...} instead of the bare answer',
    )
    args = parser.parse_args(argv)

    try:
        input_data = sys.stdin.buffer.read()
        if not input_data:
            sys.stderr.write("no image data on stdin")
            return 2

        solver = ONNXSolver()
        prediction, confidence = solver.solve_detailed(io.BytesIO(input_data))
        if prediction.startswith("ERROR"):
            sys.stderr.write(prediction)
            return 1
        if confidence < args.min_confidence:
            sys.stderr.write(
                f"low confidence {confidence:.3f} < {args.min_confidence:.3f}"
            )
            return 1
        if args.json:
            import json

            sys.stdout.write(
                json.dumps({"answer": prediction, "confidence": confidence})
            )
        else:
            sys.stdout.write(prediction)
        return 0
    except Exception as e:
        sys.stderr.write(str(e))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
