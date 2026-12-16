"""CTC decoding shared by the PyTorch and ONNX solvers."""

import numpy as np


def decode_ctc(log_probs, idx_to_char, blank=0):
    """Greedy CTC decode with a conservative confidence score.

    CTC (Connectionist Temporal Classification) lets a model output one class
    per image column while the answer only has a few characters.  Greedy
    decoding converts the per-column scores into text:

    * pick the highest-scoring class at every time step;
    * collapse adjacent duplicates (``A, A`` -> ``A``);
    * drop blanks (class 0) — blanks both separate repeated characters and
      provide "no character here" padding.

    For example ``[blank, A, A, blank, B]`` decodes to ``"AB"`` while
    ``[A, blank, A]`` decodes to ``"AA"``.

    ``log_probs`` is the model output: ``(T, B, C)`` or ``(T, C)`` of
    log-probabilities. Only the first batch item is decoded.

    Confidence is the *minimum* per-character probability of the emitted
    characters: a single uncertain character makes the whole answer unreliable,
    which is what callers want when deciding whether to submit it.
    Returns ``(text, confidence)`` with confidence in [0, 1] (0 for no output).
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
        # Skip blanks and repeated predictions next to the same character.
        if index != blank and index != previous:
            chars.append(idx_to_char[index])
            confidences.append(float(np.exp(scores[step, index])))
        previous = index

    if not confidences:
        return "", 0.0
    return "".join(chars), max(0.0, min(1.0, min(confidences)))
