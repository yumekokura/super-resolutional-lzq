import os
import sys
import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.transforms.functional import resize
from PIL import Image
from tqdm import tqdm
from torchmetrics.image import StructuralSimilarityIndexMeasure
from torch.cuda.amp import autocast, GradScaler

# ---------------------------
# 1️⃣ 环境优化
# ---------------------------
os.environ["OMP_NUM_THREADS"] = "1"
torch.backends.cudnn.benchmark = True

# ---------------------------
# 2️⃣ 添加 SwinIR 路径
# ---------------------------
sys.path.append("SwinIR")
from models.network_swinir import SwinIR

# ---------------------------
# 3️⃣ 超参数（质量优先平衡版）
# ---------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

scale = 2
epochs = 20                  # 重点：不能太少
batch_size = 2               # 稳一点，别炸显存
lr = 1e-4
patch_size = 96              # 恢复到96，SwinIR更适合
train_dir = "data/DIV2K_train_HR"
val_dir = "data/DIV2K_valid_HR"

use_amp = torch.cuda.is_available()

# 验证集不抽样，真实评估
validate_every = 1

# 只每2轮保存一次 checkpoint（减少 I/O 体感）
save_every = 2

# ---------------------------
# 4️⃣ 数据集
# ---------------------------
class DIV2KDataset(Dataset):
    def __init__(self, root_dir, patch_size=96, scale=2):
        if not os.path.exists(root_dir):
            raise FileNotFoundError(f"找不到路径: {root_dir}")

        self.files = sorted([
            os.path.join(root_dir, x)
            for x in os.listdir(root_dir)
            if x.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.webp'))
        ])
        self.transform = transforms.ToTensor()
        self.patch_size = patch_size
        self.scale = scale

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        hr = Image.open(self.files[idx]).convert("RGB")
        w, h = hr.size

        # 防止尺寸太小
        if w < self.patch_size or h < self.patch_size:
            hr = hr.resize((max(w, self.patch_size), max(h, self.patch_size)), Image.BICUBIC)
            w, h = hr.size

        # 随机裁剪
        i = random.randint(0, h - self.patch_size)
        j = random.randint(0, w - self.patch_size)
        hr = hr.crop((j, i, j + self.patch_size, i + self.patch_size))

        hr = self.transform(hr)

        # 构造 LR
        lr_img = resize(
            hr,
            [self.patch_size // self.scale, self.patch_size // self.scale],
            antialias=True
        )

        return lr_img, hr

# ---------------------------
# 5️⃣ 初始化模型
# ---------------------------
model = SwinIR(
    upscale=scale,
    img_size=patch_size,
    window_size=8,
    img_channel=3,
    embed_dim=60,
    depths=[6, 6, 6, 6],
    num_heads=[6, 6, 6, 6],
    mlp_ratio=2,
    upsampler='pixelshuffle',
    resi_connection='1conv'
).to(device)

criterion = nn.L1Loss()
optimizer = optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999))
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
scaler = GradScaler(enabled=use_amp)

# ---------------------------
# 6️⃣ 指标函数
# ---------------------------
def calc_psnr(sr, hr):
    mse = torch.mean((sr - hr) ** 2)
    if mse == 0:
        return torch.tensor(100.0, device=sr.device)
    return 20 * torch.log10(1.0 / torch.sqrt(mse))

# ---------------------------
# 7️⃣ DataLoader
# ---------------------------
train_dataset = DIV2KDataset(train_dir, patch_size=patch_size, scale=scale)
val_dataset = DIV2KDataset(val_dir, patch_size=patch_size, scale=scale)

num_workers = min(4, os.cpu_count() if os.cpu_count() else 2)

train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True,
    num_workers=num_workers,
    pin_memory=torch.cuda.is_available(),
    persistent_workers=(num_workers > 0)
)

val_loader = DataLoader(
    val_dataset,
    batch_size=1,
    shuffle=False,
    num_workers=num_workers,
    pin_memory=torch.cuda.is_available(),
    persistent_workers=(num_workers > 0)
)

# ---------------------------
# 8️⃣ 训练
# ---------------------------
best_psnr = 0.0
best_model_path = "best_swinir.pth"

print("🚀 开始训练 SwinIR（高质量平衡版）")
print(f"设备: {device}")
print(f"训练集: {len(train_dataset)}")
print(f"验证集: {len(val_dataset)}")
print(f"Patch Size: {patch_size}, Batch Size: {batch_size}, AMP: {use_amp}")
print("-" * 60)

for epoch in range(epochs):
    model.train()
    running_loss = 0.0

    pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}")
    for lr_img, hr_img in pbar:
        lr_img = lr_img.to(device, non_blocking=True)
        hr_img = hr_img.to(device, non_blocking=True)

        optimizer.zero_grad()

        with autocast(enabled=use_amp):
            sr = model(lr_img)
            loss = criterion(sr, hr_img)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()
        pbar.set_postfix(Loss=f"{loss.item():.4f}")

    scheduler.step()
    avg_loss = running_loss / len(train_loader)

    # ---------------------------
    # 验证
    # ---------------------------
    if (epoch + 1) % validate_every == 0:
        model.eval()
        total_psnr, total_ssim = 0.0, 0.0

        with torch.no_grad():
            for lr_img, hr_img in tqdm(val_loader, desc="验证中", leave=False):
                lr_img = lr_img.to(device, non_blocking=True)
                hr_img = hr_img.to(device, non_blocking=True)

                with autocast(enabled=use_amp):
                    sr = model(lr_img)

                sr = torch.clamp(sr, 0, 1)

                total_psnr += calc_psnr(sr, hr_img).item()
                total_ssim += ssim_metric(sr, hr_img).item()

        avg_psnr = total_psnr / len(val_loader)
        avg_ssim = total_ssim / len(val_loader)

        print(f"\n📌 Epoch {epoch + 1}")
        print(f"Train Loss: {avg_loss:.4f}")
        print(f"Val PSNR : {avg_psnr:.2f}")
        print(f"Val SSIM : {avg_ssim:.4f}")

        # 保存最佳模型
        if avg_psnr > best_psnr:
            best_psnr = avg_psnr
            torch.save(model.state_dict(), best_model_path)
            print(f"✅ 保存最佳模型 -> {best_model_path} (PSNR={best_psnr:.2f})")


    print("-" * 60)

print("🎉 训练完成！")
print(f"最佳 PSNR: {best_psnr:.2f}")
print(f"最佳模型文件: {best_model_path}")