"""文本验证码识别器的 PyTorch 网络定义。

这些模型遵循经典的 CRNN（Convolutional Recurrent Neural Network，卷积循环
神经网络）方案：

1. CNN 读取图像并将其转换成特征向量序列。最终特征图的每一列对应原图像的
   一个水平切片。
2. 一个小型的序列头将每个特征向量转换为字符分数。
3. CTC 损失把预测序列与标注文本对齐，而不需要我们精确知道每个字符出现的
   *位置*。

将模型定义放在本模块中（而不是放在求解器类内部），方便在训练、评估和
ONNX 导出脚本中复用。
"""

from __future__ import annotations

import torch.nn as nn
import torch.nn.functional as F


class CRNN(nn.Module):
    """带线性序列头的 CRNN（用于 PHIS/EasyConnect 验证码）。

    期望输入形状：``(B, 1, 32, 100)`` = (批大小, 灰度通道, 高度, 宽度)。
    输出形状：``(T, B, C)``，其中 ``T`` 是时间步数（100 像素宽的图像对应
    23 个时间步），``C`` 是输出类别数（包含 CTC 空白类）。
    """

    def __init__(self, num_classes, dropout=0.0):
        super().__init__()
        # 输入：1 x 32 x 100
        #
        # CNN 块 1：32x100 -> 16x50
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2, 2)

        # CNN 块 2：16x50 -> 8x25
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2, 2)

        # CNN 块 3：只对高度做池化（8x25 -> 4x25）。保留宽度可以为 CTC
        # 提供更多放置字符的时间步。
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d((2, 1))

        # CNN 块 4：池化剩余的高度（4x25 -> 1x25）。
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        self.pool4 = nn.MaxPool2d((4, 1))

        # 序列头。该模型刻意使用单个 Linear 层而不是 RNN：速度更快，
        # 且足以处理固定字体的 4 字符验证码。循环版本见下方的 CRNNBiLSTM。
        self.fc = nn.Linear(256, num_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # 每个块依次执行：卷积 -> 批归一化 -> ReLU -> 最大池化。
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))
        x = self.pool4(F.relu(self.bn4(self.conv4(x))))

        # 经过 CNN 后形状为 (B, 256, 1, ~23)。压缩高度维度并交换批
        # 与时间轴，得到供 CTC 使用的 (T, B, 256) 序列布局。
        x = x.squeeze(2)  # (B, 256, T)
        x = x.permute(2, 0, 1)  # (T, B, 256)

        # 将图像特征转换为每个类别的对数概率。
        x = self.fc(self.dropout(x))  # (T, B, num_classes)
        return F.log_softmax(x, dim=2)


class CRNNBiLSTM(nn.Module):
    """带双向 LSTM 头的 CRNN（用于原生 200x60 的 VONE 图像）。

    当序列头能够参考相邻时间步时，CTC 对齐会稳定得多。只用 Linear 层时，
    VONE 的试验模型有时会退化成只输出空白类；加入 BiLSTM 后解决了该问题。
    """

    def __init__(self, num_classes, hidden=128, dropout=0.0):
        super().__init__()
        # 四个 CNN 块。池化倍数的选择使 200x60 的输入高度降为 1，
        # 同时保留较长的水平序列。
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)

        # 双向 LSTM 会结合左右上下文读取每个特征向量。``bidirectional=True``
        # 意味着输出维度为 2 * hidden，因此后面的 Linear 使用 ``hidden * 2``。
        self.rnn = nn.LSTM(256, hidden, num_layers=1, bidirectional=True)
        self.fc = nn.Linear(hidden * 2, num_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # 高度先做两次 2 倍池化，再做两次 (高度 2 / 宽度 1) 池化。
        x = F.max_pool2d(F.relu(self.bn1(self.conv1(x))), 2)
        x = F.max_pool2d(F.relu(self.bn2(self.conv2(x))), 2)
        x = F.max_pool2d(F.relu(self.bn3(self.conv3(x))), (2, 1))
        x = F.max_pool2d(F.relu(self.bn4(self.conv4(x))), (4, 1))

        # (B, 256, 1, W) -> (W, B, 256)：供 LSTM 和 CTC 使用的时间优先布局。
        x = x.squeeze(2).permute(2, 0, 1)
        x, _ = self.rnn(x)
        return F.log_softmax(self.fc(self.dropout(x)), dim=2)


class CRNNGru(nn.Module):
    """带单向 GRU 序列头的 CRNN（BiLSTM 的轻量折中方案）。

    VONE 原生 200x60 输入；相比 BiLSTM，单向 GRU 参数量约一半，且纯 Go 只
    需实现逐时间步的三个门矩阵运算，比双向 LSTM 更容易移植。线性头在少数
    随机种子下会塌缩，若出现该问题可用此架构作为稳定替代。
    """

    def __init__(self, num_classes, hidden=128, dropout=0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        self.rnn = nn.GRU(256, hidden, num_layers=1, bidirectional=False)
        self.fc = nn.Linear(hidden, num_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.bn1(self.conv1(x))), 2)
        x = F.max_pool2d(F.relu(self.bn2(self.conv2(x))), 2)
        x = F.max_pool2d(F.relu(self.bn3(self.conv3(x))), (2, 1))
        x = F.max_pool2d(F.relu(self.bn4(self.conv4(x))), (4, 1))
        x = x.squeeze(2).permute(2, 0, 1)
        x, _ = self.rnn(x)
        return F.log_softmax(self.fc(self.dropout(x)), dim=2)


class Conv1dResidualBlock(nn.Module):
    """沿时间维的轻量残差卷积块（深度可分离 Conv1d）。

    给线性序列头补上相邻时间步的局部上下文，参数和 Go 计算量都远小于
    GRU/LSTM；输入输出形状均为 ``(B, C, T)``。
    """

    def __init__(self, channels, kernel_size=3):
        super().__init__()
        self.depthwise = nn.Conv1d(
            channels,
            channels,
            kernel_size,
            padding=kernel_size // 2,
            groups=channels,
        )
        self.pointwise = nn.Conv1d(channels, channels, kernel_size=1)

    def forward(self, x):
        return F.relu(self.pointwise(self.depthwise(x))) + x


class CRNNConv(nn.Module):
    """线性 CNN + LayerNorm + 残差 Conv1d 时间头（Go 友好）。

    与 :class:`CRNN` 的差别仅在序列头：CNN 特征先按时间步做 LayerNorm，
    再经过一层深度可分离残差 Conv1d 获得相邻列上下文，最后 Linear 分类。
    不含循环算子；Dropout 只在训练时生效，推理时无额外开销。
    """

    def __init__(self, num_classes, dropout=0.0, kernel_size=3):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        self.norm = nn.LayerNorm(256)
        self.block = Conv1dResidualBlock(256, kernel_size)
        self.fc = nn.Linear(256, num_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.bn1(self.conv1(x))), 2)
        x = F.max_pool2d(F.relu(self.bn2(self.conv2(x))), 2)
        x = F.max_pool2d(F.relu(self.bn3(self.conv3(x))), (2, 1))
        x = F.max_pool2d(F.relu(self.bn4(self.conv4(x))), (4, 1))
        # (B, 256, 1, T) -> (B, T, 256) 做 LayerNorm，再转回 (B, 256, T)
        x = x.squeeze(2).transpose(1, 2)
        x = self.norm(x)
        x = self.block(x.transpose(1, 2))
        x = x.transpose(1, 2)  # (B, T, 256)
        x = self.dropout(x)
        x = self.fc(x)  # (B, T, num_classes)
        x = x.transpose(0, 1)  # (T, B, num_classes)
        return F.log_softmax(x, dim=2)


def build_crnn(arch: str, num_classes: int, dropout: float = 0.0):
    """根据检查点中的架构名称创建模型。

    ``"bilstm"`` 选择 :class:`CRNNBiLSTM`，``"gru"`` 选择单向
    :class:`CRNNGru`，``"crnn_conv"`` 选择带 LayerNorm + Conv1d 残差头的
    :class:`CRNNConv`；其他值都回退到更简单的 :class:`CRNN`，以保持旧
    检查点仍可使用。
    """
    if arch == "bilstm":
        return CRNNBiLSTM(num_classes, dropout=dropout)
    if arch == "gru":
        return CRNNGru(num_classes, dropout=dropout)
    if arch in ("crnn_conv", "conv"):
        return CRNNConv(num_classes, dropout=dropout)
    return CRNN(num_classes, dropout=dropout)
