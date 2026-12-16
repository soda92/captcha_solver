import torch
from solver.ml_solver import CRNN, MLSolver


def export():
    # 1. 加载模型
    model_path = "model.pth"
    solver = MLSolver(model_path)  # 用于获取类别数量的辅助对象
    # CRNN 输入高度固定为 32，宽度可变，这里为 100（用于 4 个字符）
    num_classes = len(solver.classes)
    model = CRNN(num_classes)
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()

    # 2. 创建虚拟输入
    # 输入形状：(Batch=1, Channel=1, Height=32, Width=100)
    dummy_input = torch.randn(1, 1, 32, 100)

    # 3. 导出
    output_path = "model.onnx"
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        verbose=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {1: "batch_size"}},
    )

    print(f"Model exported to {output_path}")


if __name__ == "__main__":
    export()
