"""不依赖 PyTorch 的 CTC 前缀集束搜索（仅使用 numpy）。

单独放在这里，是为了让 ONNX 推理端无需导入 torch 也能解码答案。
请与 ``solver/vone_standalone.py`` 中的副本保持同步。
"""

from __future__ import annotations


def ctc_prefix_beam_decode(log_probs, blank=0, beam=16, max_len=None, top_k=1):
    """带可选硬性输出长度上限的 CTC 前缀集束搜索。

    ``log_probs`` 是形状为 (时间步, 类别数) 的对数概率数组。返回
    ``(prefix_indices, log_probability)``。集束按前缀长度分组，因此各种长度
    的候选都能在剪枝后保留，而 ``max_len`` 可以强制得到固定长度的答案，
    即使贪心解码漏掉字符（这是 VONE 的主要失败模式）。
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
        ((float(np.logaddexp(pb, pnb)), prefix) for prefix, (pb, pnb) in beams.items()),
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
