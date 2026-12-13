import onnxruntime as ort
import numpy as np
import os
from solver.decoder import decode_ctc
from solver.utils import ImgUtil


class ONNXSolver:
    def __init__(self, model_path="model.onnx", vocab_type="alphanumeric"):
        self.util = ImgUtil()
        self.model_path = model_path

        if vocab_type == "math":
            # 0-8, +, -, =, ? (No 9)
            self.chars = sorted(list("012345678+-=?"))
        else:  # Default Alphanumeric
            self.chars = sorted(list("23456789ABCDEFGHJKLMNPQRSTUVWXYZ"))

        self.classes = ["-"] + self.chars
        self.idx_to_char = {i: c for i, c in enumerate(self.classes)}

        if os.path.exists(model_path):
            self.ort_session = ort.InferenceSession(model_path)
            self.input_name = self.ort_session.get_inputs()[0].name
        else:
            print("Warning: ONNX model not found.")

    def solve_detailed(self, img_path):
        """Return ``(text, confidence)``; confidence is the weakest character.

        ``("ERROR", 0.0)`` is returned when no model is loaded so callers can
        keep the historical string contract.
        """
        if not hasattr(self, "ort_session"):
            return "ERROR", 0.0

        # Preprocess full image (100x32)
        img = self.util.preprocess(img_path)

        # Prepare input
        img_np = np.array(img, dtype=np.float32)
        img_np /= 255.0
        # (1, 1, 32, 100)
        img_np = img_np.reshape(1, 1, 32, 100)

        # Inference: (SequenceLength, Batch, NumClasses)
        outputs = self.ort_session.run(None, {self.input_name: img_np})
        return decode_ctc(outputs[0], self.idx_to_char)

    def solve(self, img_path):
        text, _ = self.solve_detailed(img_path)
        return text
