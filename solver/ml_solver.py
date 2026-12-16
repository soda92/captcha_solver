"""PyTorch inference wrapper for the text CAPTCHA models.

This module connects three pieces:

* :mod:`solver.model` – the neural network architecture (CNN + optional BiLSTM)
* :mod:`solver.vocab` – mapping between characters and class indices
* :mod:`solver.utils` – preprocessing an image into a fixed-size tensor

The model is trained with CTC loss, so inference returns a variable-length
character sequence rather than one class per fixed position.
"""

from __future__ import annotations

import torch

from solver.ctc import ctc_prefix_beam_decode  # noqa: F401 - re-exported API
from solver.model import CRNN, CRNNBiLSTM, build_crnn  # noqa: F401 - re-exported
from solver.utils import ImgUtil
from solver.vocab import build_vocab


class MLSolver:
    """Load a trained PyTorch checkpoint and decode captcha images."""

    def __init__(self, model_path="model.pth", vocab_type="alphanumeric"):
        self.util = ImgUtil()
        self.model_path = model_path
        # Inference is small enough that CPU is always used; this also keeps
        # the shipped solver independent from CUDA availability.
        self.device = torch.device("cpu")

        # Build the character table. Index 0 is always the CTC blank symbol.
        self.classes, self.char_to_idx, self.idx_to_char = build_vocab(vocab_type)
        self.chars = self.classes[1:]  # Kept for backwards compatibility.

        # ``MLSolver`` always builds the linear CRNN architecture. VONE's BiLSTM
        # checkpoints are constructed through ``build_crnn`` in their own
        # inference path.
        self.model = CRNN(len(self.classes))

        if model_path:
            try:
                # ``state_dict`` contains only learned tensors, not Python
                # class definitions, so loading is safe with weights_only-style
                # mapping to CPU.
                self.model.load_state_dict(
                    torch.load(model_path, map_location=self.device)
                )
                self.model.to(self.device)
                self.model.eval()  # Disable dropout / use running BatchNorm stats.
            except Exception:
                print("Model not loaded (training mode?)")

    def decode(self, preds):
        """Greedy CTC-decode model output for a single image.

        ``preds`` has shape ``(T, B, C)``. For batch size 1 we:

        1. Pick the most likely class at each time step (argmax).
        2. Collapse consecutive duplicate classes.
        3. Remove the blank class (index 0).

        Example: ``[blank, A, A, blank, B]`` becomes ``"AB"``.
        """
        preds = preds.argmax(dim=2).detach().cpu().numpy()
        # Assume batch size 1 for now.
        seq = preds[:, 0]

        res = []
        previous = 0  # Blank index.
        for idx in seq:
            if idx != previous and idx != 0:
                res.append(self.idx_to_char[idx])
            previous = idx
        return "".join(res)

    def solve(self, img_source):
        """Solve a captcha from a file path or file-like object."""
        img = self.util.preprocess(img_source)

        # Convert PIL image -> float tensor in [0, 1] with shape
        # (channels=1, height=32, width=100), then add a batch dimension.
        import torchvision.transforms as transforms

        tf = transforms.ToTensor()
        img_tensor = tf(img).unsqueeze(0).to(self.device)

        # No gradients are needed during inference.
        with torch.no_grad():
            preds = self.model(img_tensor)

        return self.decode(preds)

    def solve_bytes(self, image_bytes):
        """Solve a captcha provided as raw image bytes."""
        import io

        return self.solve(io.BytesIO(image_bytes))
