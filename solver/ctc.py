"""Torch-free CTC prefix beam search (numpy only).

Kept separate from ``ml_solver`` so the ONNX sidecar can decode answers without
importing torch. Keep in sync with the copy in ``solver/vone_standalone.py``.
"""

from __future__ import annotations

import numpy as np


def ctc_prefix_beam_decode(log_probs, blank=0, beam=16, max_len=None, top_k=1):
    """CTC prefix beam search with an optional hard output-length cap.

    ``log_probs`` is a (time, classes) array of log probabilities. Returns
    ``(prefix_indices, log_probability)``. The beam is grouped by prefix length,
    so candidates of every length survive pruning and ``max_len`` can force a
    fixed-length answer even when the greedy decode drops characters (the main
    VONE failure mode).
    """
    import numpy as np

    probs = np.asarray(log_probs, dtype=np.float64)
    _, classes = probs.shape
    neg_inf = -np.inf
    beams: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, neg_inf)}

    for t in range(probs.shape[0]):
        p_blank = probs[t, blank]
        nxt: dict[tuple[int, ...], list[float]] = {}

        def add(prefix, pb, pnb):
            entry = nxt.get(prefix)
            if entry is None:
                nxt[prefix] = [pb, pnb]
            else:
                entry[0] = np.logaddexp(entry[0], pb)
                entry[1] = np.logaddexp(entry[1], pnb)

        for prefix, (pb, pnb) in beams.items():
            total = np.logaddexp(pb, pnb)
            add(prefix, total + p_blank, neg_inf)
            last = prefix[-1] if prefix else None
            for c in range(classes):
                if c == blank:
                    continue
                p = probs[t, c]
                if c == last:
                    add(prefix, neg_inf, pnb + p)
                    if max_len is None or len(prefix) < max_len:
                        add(prefix + (c,), neg_inf, pb + p)
                elif max_len is None or len(prefix) < max_len:
                    add(prefix + (c,), neg_inf, total + p)

        by_len: dict[int, list] = {}
        for prefix, (pb, pnb) in nxt.items():
            by_len.setdefault(len(prefix), []).append(
                (float(np.logaddexp(pb, pnb)), prefix, pb, pnb)
            )
        beams = {}
        for items in by_len.values():
            items.sort(key=lambda item: item[0], reverse=True)
            for _, prefix, pb, pnb in items[:beam]:
                beams[prefix] = (pb, pnb)

    if not beams:
        return [], float(neg_inf) if top_k > 1 else ((), float(neg_inf))
    ranked = sorted(
        (
            (float(np.logaddexp(pb, pnb)), prefix)
            for prefix, (pb, pnb) in beams.items()
        ),
        key=lambda item: item[0],
        reverse=True,
    )
    results = [(prefix, total) for total, prefix in ranked]
    if max_len is not None:
        exact = [(prefix, total) for prefix, total in results if len(prefix) == max_len]
        if exact:
            results = exact
    if top_k > 1:
        return results[:top_k]
    return results[0]
