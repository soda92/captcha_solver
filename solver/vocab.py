"""Character sets and index mappings used by the text CAPTCHA models.

A CTC model predicts an integer class index at every time step, so we need a
stable, fixed ordering of all characters.  Index ``0`` is always reserved for
CTC's special "blank" symbol.  Keeping the vocabulary definitions in one place
prevents training, PyTorch inference, and ONNX inference from silently using
different class orders.
"""

from __future__ import annotations

# Digits + uppercase letters, excluding visually ambiguous characters.
# (EasyConnect / PHIS style CAPTCHAs use this alphabet.)
ALPHANUMERIC_CHARSET = "23456789ABCDEFGHJKLMNPQRSTUVWXYZ"

# Math CAPTCHA expressions such as "8-5=?" or "3+4=?".
# Note: ``sorted()`` determines the final index order, not the order written
# here.  The blank class is prepended afterwards as index 0.
MATH_CHARSET = "0123456789+-=?"

# Special label stored at index 0. It never appears in the final answer; CTC
# uses it to separate repeated characters (e.g. blank between two "A"s).
BLANK_CHAR = "-"


def build_vocab(vocab_type: str = "alphanumeric"):
    """Return ``(classes, char_to_idx, idx_to_char)`` for a vocabulary type.

    ``classes`` is a list where position ``i`` is the character represented by
    model output index ``i``.  The first entry is always the CTC blank.

    Examples
    --------
    >>> classes, char_to_idx, idx_to_char = build_vocab("math")
    >>> char_to_idx["+"] == classes.index("+")
    True
    """
    if vocab_type == "math":
        chars = sorted(MATH_CHARSET)
    else:
        chars = sorted(ALPHANUMERIC_CHARSET)

    classes = [BLANK_CHAR] + chars
    char_to_idx = {char: idx for idx, char in enumerate(classes)}
    idx_to_char = dict(enumerate(classes))
    return classes, char_to_idx, idx_to_char
