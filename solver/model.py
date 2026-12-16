"""PyTorch network definitions for the text CAPTCHA recognisers.

The models follow the classic CRNN (Convolutional Recurrent Neural Network)
recipe:

1. A CNN reads the image and turns it into a sequence of feature vectors.
   Each column of the final feature map represents a horizontal slice of the
   original image.
2. A small sequence head turns each feature vector into character scores.
3. CTC loss aligns the predicted sequence with the ground-truth text without
   needing us to know exactly *where* each character appears.

Keeping model definitions in this module (instead of inside the solver class)
makes it easy to reuse them from training, evaluation, and ONNX export scripts.
"""

from __future__ import annotations

import torch.nn as nn
import torch.nn.functional as F


class CRNN(nn.Module):
    """CRNN with a linear sequence head (used for PHIS/EasyConnect captchas).

    Expected input shape: ``(B, 1, 32, 100)`` = (batch, grayscale channel,
    height, width).  Output shape: ``(T, B, C)`` where ``T`` is the number of
    time steps (23 for a 100-pixel-wide image) and ``C`` is the number of
    output classes including the CTC blank.
    """

    def __init__(self, num_classes):
        super().__init__()
        # Input: 1 x 32 x 100
        #
        # CNN block 1: 32x100 -> 16x50
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2, 2)

        # CNN block 2: 16x50 -> 8x25
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2, 2)

        # CNN block 3: only pool the height (8x25 -> 4x25). Keeping the width
        # gives us more time steps for CTC to place characters.
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d((2, 1))

        # CNN block 4: pool the remaining height (4x25 -> 1x25).
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        self.pool4 = nn.MaxPool2d((4, 1))

        # Sequence head. This model deliberately uses a single Linear layer
        # instead of an RNN: it is faster and sufficient for fixed-font 4-char
        # captchas. See CRNNBiLSTM below for the recurrent variant.
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        # Each block: convolution -> batch norm -> ReLU -> max pool.
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))
        x = self.pool4(F.relu(self.bn4(self.conv4(x))))

        # After the CNN: (B, 256, 1, ~23). Squeeze the height dimension and
        # swap batch/time axes so the sequence is (T, B, 256) for CTC.
        x = x.squeeze(2)  # (B, 256, T)
        x = x.permute(2, 0, 1)  # (T, B, 256)

        # Convert image features into per-class log-probabilities.
        x = self.fc(x)  # (T, B, num_classes)
        return F.log_softmax(x, dim=2)


class CRNNBiLSTM(nn.Module):
    """CRNN with a bidirectional LSTM head (used for native 200x60 VONE images).

    CTC alignment is much more stable when the sequence head can look at
    neighbouring time steps.  With only a Linear layer, the VONE pilot model
    sometimes collapsed to outputting only blanks; adding a BiLSTM fixed that.
    """

    def __init__(self, num_classes, hidden=128):
        super().__init__()
        # Four CNN blocks. The pooling factors are chosen so a 200x60 input is
        # reduced to height 1 while retaining a long horizontal sequence.
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)

        # Bidirectional LSTM reads each feature vector together with its left
        # and right context. ``bidirectional=True`` means output size is
        # 2 * hidden, which is why the following Linear uses ``hidden * 2``.
        self.rnn = nn.LSTM(256, hidden, num_layers=1, bidirectional=True)
        self.fc = nn.Linear(hidden * 2, num_classes)

    def forward(self, x):
        # Pool height twice by 2, then twice by (height 2 / 4, width 1).
        x = F.max_pool2d(F.relu(self.bn1(self.conv1(x))), 2)
        x = F.max_pool2d(F.relu(self.bn2(self.conv2(x))), 2)
        x = F.max_pool2d(F.relu(self.bn3(self.conv3(x))), (2, 1))
        x = F.max_pool2d(F.relu(self.bn4(self.conv4(x))), (4, 1))

        # (B, 256, 1, W) -> (W, B, 256): time-major layout for LSTM + CTC.
        x = x.squeeze(2).permute(2, 0, 1)
        x, _ = self.rnn(x)
        return F.log_softmax(self.fc(x), dim=2)


def build_crnn(arch: str, num_classes: int):
    """Create a model by checkpoint architecture name.

    ``"bilstm"`` selects :class:`CRNNBiLSTM`; anything else falls back to the
    simpler :class:`CRNN` so old checkpoints keep working.
    """
    if arch == "bilstm":
        return CRNNBiLSTM(num_classes)
    return CRNN(num_classes)
