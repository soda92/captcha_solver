"""PyTorch 与 ONNX 求解器共用的 CTC 解码。"""

import numpy as np


def decode_ctc(log_probs, idx_to_char, blank=0):
    """带保守置信度的贪心 CTC 解码。

    CTC（Connectionist Temporal Classification，连接时序分类）允许模型为图像
    的每一列输出一个类别，而最终答案只有几个字符。贪心解码按下面的步骤把
    每列的分数转换成文本：

    * 在每个时间步选出得分最高的类别；
    * 合并相邻的重复类别（``A, A`` -> ``A``）；
    * 去掉空白类（第 0 类）——空白既用于分隔重复字符，也充当
      “此处没有字符”的填充。

    例如 ``[blank, A, A, blank, B]`` 解码为 ``"AB"``，而
    ``[A, blank, A]`` 解码为 ``"AA"``。

    ``log_probs`` 是模型输出：形状为 ``(T, B, C)`` 或 ``(T, C)`` 的对数概率。
    只解码批次中的第一个样本。

    置信度取所有已输出字符中每个字符概率的*最小值*：只要有一个字符不确定，
    整个答案就不可靠，调用方在决定是否提交答案时正需要这样的信号。
    返回 ``(text, confidence)``，其中 confidence 位于 [0, 1]（无输出时为 0）。
    """
    scores = np.asarray(log_probs, dtype=np.float64)
    if scores.ndim == 3:
        scores = scores[:, 0, :]
    if scores.ndim != 2:
        raise ValueError(f"expected (T, B, C) or (T, C), got {scores.shape}")

    indices = scores.argmax(axis=1)
    chars = []
    confidences = []
    previous = blank
    for step, index in enumerate(indices):
        index = int(index)
        # 跳过空白类，以及与上一个字符相同的重复预测。
        if index != blank and index != previous:
            chars.append(idx_to_char[index])
            confidences.append(float(np.exp(scores[step, index])))
        previous = index

    if not confidences:
        return "", 0.0
    return "".join(chars), max(0.0, min(1.0, min(confidences)))
