"""文本验证码模型使用的字符集与索引映射。

CTC 模型会在每个时间步预测一个整数类别索引，因此我们需要为所有字符维护
一个稳定且固定的顺序。索引 ``0`` 始终保留给 CTC 的特殊“空白”符号。把词表
定义集中在一处，可以避免训练、PyTorch 推理和 ONNX 推理在不知不觉中使用
不同的类别顺序。
"""

from __future__ import annotations

# 数字 + 大写字母，排除容易混淆的字符。
# （EasyConnect / PHIS 风格的验证码使用这个字符表。）
ALPHANUMERIC_CHARSET = "23456789ABCDEFGHJKLMNPQRSTUVWXYZ"

# 数学验证码表达式，例如 "8-5=?" 或 "3+4=?"。
# 注意：最终的索引顺序由 ``sorted()`` 决定，而不是这里书写的顺序。
# 空白类随后会作为索引 0 添加到最前面。
MATH_CHARSET = "0123456789+-=?"

# 存储在索引 0 的特殊标签。它永远不会出现在最终答案中；CTC 用它来分隔
# 重复字符（例如两个 "A" 之间的空白）。
BLANK_CHAR = "-"


def build_vocab(vocab_type: str = "alphanumeric"):
    """返回指定词表类型的 ``(classes, char_to_idx, idx_to_char)``。

    ``classes`` 是一个列表，位置 ``i`` 处的字符对应模型输出索引 ``i``。
    第一项始终是 CTC 空白类。

    示例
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
