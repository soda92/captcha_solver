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


class _ConvBackbone(nn.Module):
    """四个 Conv+BN 块组成的共享特征提取器。

    输出 ``(B, 256, 1, T)``：高度被池化到 1，宽度保留为 CTC 的时间维。
    保持 ``conv1..conv4`` 和 ``bn1..bn4`` 的属性名不变，以兼容
    ``model_phis.pth`` 以及已有 VONE 检查点的 state_dict 键名。
    """

    def __init__(self, image_height=32):
        super().__init__()
        if image_height < 8 or image_height % 8 != 0:
            raise ValueError("image_height must be a positive multiple of 8")
        # 前三个池化把高度缩小 8 倍，最后一个池化收束到 1。对 32 高的旧
        # 输入该核为 4，对 48 高的高分辨率输入该核为 6。
        self.last_pool_h = image_height // 8
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)

    def forward_map(self, x):
        """返回 ``(B, 256, 1, T)`` 的特征图。"""
        x = F.max_pool2d(F.relu(self.bn1(self.conv1(x))), 2)
        x = F.max_pool2d(F.relu(self.bn2(self.conv2(x))), 2)
        x = F.max_pool2d(F.relu(self.bn3(self.conv3(x))), (2, 1))
        x = F.max_pool2d(F.relu(self.bn4(self.conv4(x))), (self.last_pool_h, 1))
        return x

    def forward_sequence(self, x):
        """返回时间优先的序列 ``(T, B, 256)``。"""
        return self.forward_map(x).squeeze(2).permute(2, 0, 1)


class CRNN(_ConvBackbone):
    """带线性序列头的 CRNN（用于 PHIS/EasyConnect 验证码）。

    期望输入形状：``(B, 1, 32, 100)`` = (批大小, 灰度通道, 高度, 宽度)。
    输出形状：``(T, B, C)``，其中 ``T`` 是时间步数（100 像素宽的图像对应
    25 个时间步），``C`` 是输出类别数（包含 CTC 空白类）。
    """

    def __init__(self, num_classes, dropout=0.0, image_height=32):
        super().__init__(image_height=image_height)
        # 序列头刻意使用单个 Linear 层而不是 RNN：速度更快，
        # 且足以处理固定字体的 4 字符验证码。循环版本见 CRNNBiLSTM。
        self.fc = nn.Linear(256, num_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.forward_sequence(x)
        return F.log_softmax(self.fc(self.dropout(x)), dim=2)


class CRNNBiLSTM(_ConvBackbone):
    """带双向 LSTM 头的 CRNN（用于原生 200x60 的 VONE 图像）。

    当序列头能够参考相邻时间步时，CTC 对齐会稳定得多。只用 Linear 层时，
    VONE 的试验模型有时会退化成只输出空白类；加入 BiLSTM 后解决了该问题。
    """

    def __init__(self, num_classes, hidden=128, dropout=0.0, image_height=32):
        super().__init__(image_height=image_height)
        # 双向 LSTM 会结合左右上下文读取每个特征向量。``bidirectional=True``
        # 意味着输出维度为 2 * hidden，因此后面的 Linear 使用 ``hidden * 2``。
        self.rnn = nn.LSTM(256, hidden, num_layers=1, bidirectional=True)
        self.fc = nn.Linear(hidden * 2, num_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # (B, 256, 1, W) -> (W, B, 256)：供 LSTM 和 CTC 使用的时间优先布局。
        x = self.forward_sequence(x)
        x, _ = self.rnn(x)
        return F.log_softmax(self.fc(self.dropout(x)), dim=2)


class CRNNGru(_ConvBackbone):
    """带单向 GRU 序列头的 CRNN（BiLSTM 的轻量折中方案）。

    VONE 原生 200x60 输入；相比 BiLSTM，单向 GRU 参数量约一半，且纯 Go 只
    需实现逐时间步的三个门矩阵运算，比双向 LSTM 更容易移植。线性头在少数
    随机种子下会塌缩，若出现该问题可用此架构作为稳定替代。
    """

    def __init__(self, num_classes, hidden=128, dropout=0.0, image_height=32):
        super().__init__(image_height=image_height)
        self.rnn = nn.GRU(256, hidden, num_layers=1, bidirectional=False)
        self.fc = nn.Linear(hidden, num_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.forward_sequence(x)
        x, _ = self.rnn(x)
        return F.log_softmax(self.fc(self.dropout(x)), dim=2)


class Conv1dResidualBlock(nn.Module):
    """沿时间维的轻量残差卷积块（深度可分离 Conv1d）。

    给线性序列头补上相邻时间步的局部上下文，参数和 Go 计算量都远小于
    GRU/LSTM；输入输出形状均为 ``(B, C, T)``。
    """

    def __init__(self, channels, kernel_size=3, dilation=1):
        super().__init__()
        self.depthwise = nn.Conv1d(
            channels,
            channels,
            kernel_size,
            padding=(kernel_size // 2) * dilation,
            dilation=dilation,
            groups=channels,
        )
        self.pointwise = nn.Conv1d(channels, channels, kernel_size=1)

    def forward(self, x):
        return F.relu(self.pointwise(self.depthwise(x))) + x


class CRNNConv(_ConvBackbone):
    """线性 CNN + LayerNorm + 残差 Conv1d 时间头（Go 友好）。

    与 :class:`CRNN` 的差别仅在序列头：CNN 特征先按时间步做 LayerNorm，
    再经过一层深度可分离残差 Conv1d 获得相邻列上下文，最后 Linear 分类。
    不含循环算子；Dropout 只在训练时生效，推理时无额外开销。
    """

    def __init__(self, num_classes, dropout=0.0, kernel_size=3, image_height=32):
        super().__init__(image_height=image_height)
        self.norm = nn.LayerNorm(256)
        self.block = Conv1dResidualBlock(256, kernel_size)
        self.fc = nn.Linear(256, num_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.forward_map(x)  # (B, 256, 1, T)
        # (B, 256, 1, T) -> (B, T, 256) 做 LayerNorm，再转回 (B, 256, T)
        x = x.squeeze(2).transpose(1, 2)
        x = self.norm(x)
        x = self.block(x.transpose(1, 2))
        x = x.transpose(1, 2)  # (B, T, 256)
        x = self.dropout(x)
        x = self.fc(x)  # (B, T, num_classes)
        x = x.transpose(0, 1)  # (T, B, num_classes)
        return F.log_softmax(x, dim=2)


class CRNNConv2(_ConvBackbone):
    """Two residual Conv1d blocks with a dilated second block (Go-friendly).

    The first block uses kernel 3 / dilation 1 and the second uses kernel 3 /
    dilation 2. Together the receptive field spans seven timesteps (~28 input
    pixels), enough to use neighbouring letter context without recurrent ops.
    """

    def __init__(self, num_classes, dropout=0.0, image_height=32):
        super().__init__(image_height=image_height)
        self.norm = nn.LayerNorm(256)
        self.block1 = Conv1dResidualBlock(256, kernel_size=3, dilation=1)
        self.block2 = Conv1dResidualBlock(256, kernel_size=3, dilation=2)
        self.fc = nn.Linear(256, num_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.forward_map(x)
        x = x.squeeze(2).transpose(1, 2)
        x = self.norm(x)
        x = self.block1(x.transpose(1, 2))
        x = self.block2(x)
        x = x.transpose(1, 2)
        x = self.dropout(x)
        x = self.fc(x).transpose(0, 1)
        return F.log_softmax(x, dim=2)


def build_crnn(arch: str, num_classes: int, dropout: float = 0.0, image_height: int = 32):
    """根据检查点中的架构名称创建模型。

    ``"bilstm"`` 选择 :class:`CRNNBiLSTM`，``"gru"`` 选择单向
    :class:`CRNNGru`，``"crnn_conv2"`` 选择两层空洞残差卷积头
    :class:`CRNNConv2`，``"crnn_conv"`` 选择单层版本 :class:`CRNNConv`；
    其他值都回退到更简单的 :class:`CRNN`，以保持旧检查点仍可使用。
    """
    if arch == "bilstm":
        return CRNNBiLSTM(num_classes, dropout=dropout, image_height=image_height)
    if arch == "gru":
        return CRNNGru(num_classes, dropout=dropout, image_height=image_height)
    if arch == "crnn_conv2":
        return CRNNConv2(num_classes, dropout=dropout, image_height=image_height)
    if arch in ("crnn_conv", "conv"):
        return CRNNConv(num_classes, dropout=dropout, image_height=image_height)
    return CRNN(num_classes, dropout=dropout, image_height=image_height)
