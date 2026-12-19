"""文本验证码模型的 PyTorch 推理封装。

本模块串联三个部分：

* :mod:`solver.model` – 神经网络结构（CNN + 可选的 BiLSTM）
* :mod:`solver.vocab` – 字符与类别索引之间的映射
* :mod:`solver.utils` – 将图像预处理成固定尺寸的张量

模型使用 CTC 损失训练，因此推理输出的是变长字符序列，而不是每个固定位置
对应一个类别。
"""

from __future__ import annotations

import torch

from solver.ctc import ctc_prefix_beam_decode  # noqa: F401 - 重新导出的 API
from solver.model import (  # noqa: F401 - 重新导出
    CRNN,
    CRNNBiLSTM,
    CRNNConv,
    CRNNGru,
    build_crnn,
)
from solver.utils import ImgUtil
from solver.vocab import build_vocab


class MLSolver:
    """加载已训练的 PyTorch 检查点并解码验证码图像。"""

    def __init__(self, model_path="model.pth", vocab_type="alphanumeric"):
        self.util = ImgUtil()
        self.model_path = model_path
        # 推理计算量很小，因此始终使用 CPU；这也让发布的求解器不依赖
        # CUDA 是否可用。
        self.device = torch.device("cpu")

        # 构建字符表。索引 0 始终是 CTC 的空白符号。
        self.classes, self.char_to_idx, self.idx_to_char = build_vocab(vocab_type)
        self.chars = self.classes[1:]  # 为向后兼容而保留。

        # ``MLSolver`` 始终构建线性 CRNN 结构。VONE 的 BiLSTM 检查点会在
        # 各自的推理路径中通过 ``build_crnn`` 构建。
        self.model = CRNN(len(self.classes))

        if model_path:
            try:
                # ``state_dict`` 只包含学习到的张量，不包含 Python 类定义，
                # 因此用类似 weights_only 的方式映射到 CPU 加载是安全的。
                self.model.load_state_dict(
                    torch.load(model_path, map_location=self.device)
                )
                self.model.to(self.device)
                self.model.eval()  # 关闭 dropout / 使用 BatchNorm 的运行统计量。
            except Exception:
                print("Model not loaded (training mode?)")

    def decode(self, preds):
        """对单张图像的模型输出做贪心 CTC 解码。

        ``preds`` 的形状为 ``(T, B, C)``，其中 T 是时间步数、B 是批大小、
        C 是类别数。对于批大小为 1 的输入，我们依次：

        1. 在每个时间步选出最可能的类别（argmax）。
        2. 合并相邻的重复类别。
        3. 去掉空白类（索引 0）。

        示例：``[blank, A, A, blank, B]`` 变成 ``"AB"``。
        """
        preds = preds.argmax(dim=2).detach().cpu().numpy()
        # 目前假定批大小为 1。
        seq = preds[:, 0]

        res = []
        previous = 0  # 空白类索引。
        for idx in seq:
            if idx != previous and idx != 0:
                res.append(self.idx_to_char[idx])
            previous = idx
        return "".join(res)

    def solve(self, img_source):
        """从文件路径或类文件对象求解验证码。"""
        img = self.util.preprocess(img_source)

        # 将 PIL 图像转换为 [0, 1] 范围内的浮点张量，形状为
        # (通道数=1, 高=32, 宽=100)，然后增加一个批次维度。
        import torchvision.transforms as transforms

        tf = transforms.ToTensor()
        img_tensor = tf(img).unsqueeze(0).to(self.device)

        # 推理时不需要计算梯度。
        with torch.no_grad():
            preds = self.model(img_tensor)

        return self.decode(preds)

    def solve_bytes(self, image_bytes):
        """求解以原始图像字节提供的验证码。"""
        import io

        return self.solve(io.BytesIO(image_bytes))
