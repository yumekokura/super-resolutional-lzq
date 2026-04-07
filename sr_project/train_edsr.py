import os
import math
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.transforms.functional import resize
from PIL import Image
from torchmetrics.image import StructuralSimilarityIndexMeasure
from torchsr.models import edsr
from tqdm import tqdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------
# 超参数
# ---------------------------
scale = 2
epochs = 6
batch_size = 8
lr = 1e-4
patch_size = 96

train_dir = "data/DIV2K_train_HR"
val_dir = "data/DIV2K_valid_HR"

# ---------------------------
# 数据集
# ---------------------------
class DIV2KDataset(Dataset):
    def __init__(self, root_dir):
        self.files = [os.path.join(root_dir, x) for x in os.listdir(root_dir)]
        self.transform = transforms.ToTensor()

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        hr = Image.open(self.files[idx]).convert("RGB")

        # 随机裁剪
        i = torch.randint(0, hr.height - patch_size, (1,)).item()
        j = torch.randint(0, hr.width - patch_size, (1,)).item()
        hr = hr.crop((j, i, j + patch_size, i + patch_size))

        hr = self.transform(hr)

        # 在线 bicubic 下采样
        lr_img = resize(hr, [patch_size // scale, patch_size // scale])

        return lr_img, hr

# ---------------------------
# DataLoader
# ---------------------------
train_loader = DataLoader(DIV2KDataset(train_dir), batch_size=batch_size, shuffle=True)
val_loader = DataLoader(DIV2KDataset(val_dir), batch_size=1, shuffle=False)

# ---------------------------
# 模型
# ---------------------------
model = edsr(scale=scale).to(device)
criterion = nn.L1Loss()
optimizer = optim.Adam(model.parameters(), lr=lr)

ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)

best_psnr = 0

# ---------------------------
# PSNR计算
# ---------------------------
def calc_psnr(sr, hr):
    mse = torch.mean((sr - hr) ** 2)
    return 20 * torch.log10(1.0 / torch.sqrt(mse))

# ---------------------------
# 训练
# ---------------------------
for epoch in range(epochs):

    model.train()
    total_loss = 0

    for lr_img, hr_img in tqdm(train_loader):
        lr_img, hr_img = lr_img.to(device), hr_img.to(device)

        sr = model(lr_img)
        loss = criterion(sr, hr_img)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    # 验证
    model.eval()
    total_psnr = 0
    total_ssim = 0

    with torch.no_grad():
        for lr_img, hr_img in val_loader:
            lr_img, hr_img = lr_img.to(device), hr_img.to(device)
            sr = model(lr_img)

            psnr = calc_psnr(sr, hr_img)
            ssim = ssim_metric(sr, hr_img)

            total_psnr += psnr.item()
            total_ssim += ssim.item()

    avg_psnr = total_psnr / len(val_loader)
    avg_ssim = total_ssim / len(val_loader)

    print(f"Epoch {epoch+1}")
    print(f"Train Loss: {total_loss/len(train_loader):.4f}")
    print(f"Val PSNR: {avg_psnr:.2f} | SSIM: {avg_ssim:.4f}")

    # 保存最佳模型
    if avg_psnr > best_psnr:
        best_psnr = avg_psnr
        torch.save(model.state_dict(), "best_edsr.pth")
        print("Saved best model.")

print("Training finished.")
