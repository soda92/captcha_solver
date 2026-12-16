"""所有文本验证码求解器共用的图像预处理。

神经网络要求每个输入张量的形状完全一致，但实际抓取的验证码图像尺寸各异，
并且包含彩色或抗锯齿像素。``ImgUtil.preprocess`` 通过四个步骤对图像做归一化：

1. 转为灰度图（从三个通道变成一个通道）。
2. 使用接近主导背景亮度的阈值二值化为纯黑/纯白。文字变为黑色（0），
   背景变为白色。
3. 在保持宽高比的前提下缩放到目标高度。
4. 将结果粘贴（或压扁）到目标宽度的白色画布上。
"""

from PIL import Image


class ImgUtil:
    """将任意验证码图像转换为固定尺寸的灰度图像。"""

    def __init__(self, img_size=(100, 32)):
        # (宽度, 高度) —— 注意这与 PyTorch 的 (高度, 宽度) 约定不同；
        # 下方的缩放代码会显式解包后再使用。
        self.img_size = img_size  # (宽, 高)

    def preprocess(self, img_path):
        """返回模式为 ``"L"``、尺寸为 ``self.img_size`` 的 ``PIL.Image``。

        ``img_path`` 可以是文件系统路径，也可以是任意类文件对象（例如由
        HTTP 请求字节构造的 ``io.BytesIO``）。
        """
        # --- 步骤 1：灰度化 ---
        # 此时像素值范围为 0（黑）.. 255（白）。
        if hasattr(img_path, "read"):
            img = Image.open(img_path).convert("L")
        else:
            img = Image.open(str(img_path)).convert("L")

        # --- 步骤 2：二值化阈值 ---
        # 直方图统计每个亮度值的像素数量。出现最多的亮度被视为背景色。
        # 比该亮度更暗（留出少量余量）的像素被视为文字。
        hist = img.histogram()
        bg_color = hist.index(max(hist))
        threshold = max(bg_color - 10, 50)

        # 255 = 白色背景，0 = 黑色前景/文字。
        img = img.point(lambda p: 255 if p > threshold else 0)

        # --- 步骤 3：缩放到目标高度，同时保持宽高比 ---
        target_w, target_h = self.img_size
        w, h = img.size

        scale = target_h / h
        new_w = int(w * scale)
        new_h = target_h

        # 使用 NEAREST 可以在缩放时保持二值化边缘清晰。
        img = img.resize((new_w, new_h), Image.Resampling.NEAREST)

        # --- 步骤 4：放置到宽度恰好为目标宽度的白色画布上 ---
        new_img = Image.new("L", (target_w, target_h), 255)

        if new_w > target_w:
            # 过宽：水平压扁以适应画布（竖版验证码中较罕见）。
            img = img.resize((target_w, target_h), Image.Resampling.NEAREST)
            new_img.paste(img, (0, 0))
        else:
            # 否则水平居中，并在两侧补白。
            x_pad = (target_w - new_w) // 2
            new_img.paste(img, (x_pad, 0))

        return new_img
