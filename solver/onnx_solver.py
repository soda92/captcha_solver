import onnxruntime as ort
import numpy as np
import os
from solver.decoder import decode_ctc
from solver.utils import ImgUtil
from solver.vocab import build_vocab


class ONNXSolver:
    def __init__(self, model_path="model.onnx", vocab_type="alphanumeric"):
        self.util = ImgUtil()
        self.model_path = model_path

        # 保持词表顺序与 PyTorch 训练器完全一致。
        self.classes, _char_to_idx, self.idx_to_char = build_vocab(vocab_type)
        self.chars = self.classes[1:]  # 为向后兼容而保留。

        if os.path.exists(model_path):
            self.ort_session = ort.InferenceSession(model_path)
            self.input_name = self.ort_session.get_inputs()[0].name
        else:
            print("Warning: ONNX model not found.")

    def solve_detailed(self, img_path):
        """返回 ``(text, confidence)``；置信度取最弱字符的概率。

        未加载模型时返回 ``("ERROR", 0.0)``，以保持调用方依赖的
        历史字符串约定。
        """
        if not hasattr(self, "ort_session"):
            return "ERROR", 0.0

        # 预处理完整图像（100x32）
        img = self.util.preprocess(img_path)

        # 准备输入
        img_np = np.array(img, dtype=np.float32)
        img_np /= 255.0
        # 形状为 (1, 1, 32, 100)
        img_np = img_np.reshape(1, 1, 32, 100)

        # 推理输出：(序列长度, 批大小, 类别数)
        outputs = self.ort_session.run(None, {self.input_name: img_np})
        return decode_ctc(outputs[0], self.idx_to_char)

    def solve(self, img_path):
        text, _ = self.solve_detailed(img_path)
        return text
