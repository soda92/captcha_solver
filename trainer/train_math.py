import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from pathlib import Path
from solver.ml_solver import MLSolver
from solver.utils import ImgUtil

# 训练配置
OVERSAMPLE = 5
EPOCHS = 100
MODEL_OUT = "model_math.pth"
DATA_DIR = "num_captchas"


class MathCaptchaDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.samples = []
        self.util = ImgUtil()

        # 获取数学字符映射表
        self.solver = MLSolver(model_path="", vocab_type="math")
        self.char_to_idx = self.solver.char_to_idx

        files = list(self.root_dir.glob("*.jpeg")) + list(self.root_dir.glob("*.png"))
        print(f"Loading {len(files)} images from {root_dir}...")

        for f in files:
            # 处理后缀：8-5_1.jpeg -> 8-5
            label_str = f.stem.split("_")[0]

            # 文件名可能类似 '8-5'、'3+4'。
            # 我们将文件名视为真实标签。

            # 在标签后追加 =?，因为图片中包含它
            label_str += "=?"

            try:
                # 预处理整张图片
                img = self.util.preprocess(f)

                # 将标签转换为索引
                label_indices = []
                valid = True
                for c in label_str:
                    if c in self.char_to_idx:
                        label_indices.append(self.char_to_idx[c])
                    else:
                        print(
                            f"Warning: Character '{c}' in {f.name} not in math vocab."
                        )
                        valid = False
                        break

                if valid and len(label_indices) > 0:
                    self.samples.append(
                        (img, torch.tensor(label_indices, dtype=torch.long))
                    )
            except Exception as e:
                print(f"Error {f}: {e}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img, label = self.samples[idx]
        if self.transform:
            img = self.transform(img)
        return img, label


# 自定义 collate 函数：默认的 DataLoader 合并方式无法堆叠
# 长度不同的标签，因此将它们拼接成一个一维张量，并保留一个
# 单独的长度张量供 CTC 使用。
def collate_fn(batch):
    images, labels = zip(*batch)
    images = torch.stack(images, 0)

    target_lengths = torch.tensor([len(t) for t in labels], dtype=torch.long)
    targets = torch.cat(labels)  # 供 CTCLoss 使用的一维扁平张量

    return images, targets, target_lengths


def train_fixed(progress_callback=None):
    # 较强的数据增强
    train_transform = transforms.Compose(
        [
            transforms.RandomAffine(
                degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1), shear=10
            ),
            transforms.ToTensor(),
        ]
    )

    dataset = MathCaptchaDataset(DATA_DIR, transform=train_transform)
    if len(dataset) == 0:
        print("No data.")
        return

    dataset = torch.utils.data.ConcatDataset([dataset] * OVERSAMPLE)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True, collate_fn=collate_fn)

    solver = MLSolver(model_path="", vocab_type="math")
    model = solver.model
    device = torch.device("cpu")
    model.to(device)
    model.train()

    # CTC 将变长表达式（例如 "8-5=?"）与模型固定的
    # 水平时间步数对齐。空白类别是类别 0。
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    print(f"Training Math CRNN for {EPOCHS} epochs...")

    try:
        for epoch in range(EPOCHS):
            running_loss = 0.0

            for images, targets, target_lengths in dataloader:
                images = images.to(device)
                targets = targets.to(device)

                # (T, B, C)：图像每个水平切片的得分。
                preds = model(images)

                # 标签长度各不相同（"8-5" 与 "10+2"），因此 CTC 需要每个样本的
                # 预测长度和目标长度。
                batch_size = images.size(0)
                input_lengths = torch.full(
                    (batch_size,), preds.size(0), dtype=torch.long
                )

                loss = criterion(preds, targets, input_lengths, target_lengths)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                running_loss += loss.item()

            avg_loss = running_loss / len(dataloader)
            print(f"Epoch {epoch + 1} - Loss: {avg_loss:.4f}")

            if progress_callback:
                should_continue = progress_callback(epoch + 1, avg_loss, model)
                if should_continue is False:
                    print("Stopping requested by callback.")
                    break

    except KeyboardInterrupt:
        print("\nTraining interrupted by user. Saving model...")

    torch.save(model.state_dict(), MODEL_OUT)
    print(f"Model saved to {MODEL_OUT}")


if __name__ == "__main__":
    train_fixed()
