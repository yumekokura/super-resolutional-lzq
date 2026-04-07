import os
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.transforms.functional import resize
from PIL import Image
from torchmetrics.image import StructuralSimilarityIndexMeasure
from torchsr.models import edsr
import sys

# 导入你自己的 SRCNN
from train_srcnn import SRCNN

sys.path.append("SwinIR")
from SwinIR import SwinIR

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

scale = 2
val_dir = "data/DIV2K_valid_HR"

# ----------------------
# 数据集
# ----------------------
class ValDataset(torch.utils.data.Dataset):
    def __init__(self, root):
        self.files = sorted([
            os.path.join(root, x)
            for x in os.listdir(root)
            if x.endswith(".png")
        ])
        self.transform = transforms.ToTensor()

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        hr = Image.open(self.files[idx]).convert("RGB")
        hr = self.transform(hr)

        lr = resize(hr, [hr.shape[1]//scale, hr.shape[2]//scale])
        bicubic = resize(lr, [hr.shape[1], hr.shape[2]])

        return lr, hr, bicubic


val_loader = DataLoader(ValDataset(val_dir), batch_size=1, shuffle=False)

# ----------------------
# 加载模型
# ----------------------

# SRCNN（使用你自己写的）
srcnn_model = SRCNN().to(device)
srcnn_model.load_state_dict(torch.load("best_srcnn.pth"))
srcnn_model.eval()

# EDSR
edsr_model = edsr(scale=scale).to(device)
edsr_model.load_state_dict(torch.load("best_edsr.pth"))
edsr_model.eval()

# SwinIR
swinir_model = SwinIR(
    upscale=scale,
    img_size=96,
    window_size=8,
    img_channel=3,
    embed_dim=60,
    depths=[6,6,6,6],
    num_heads=[6,6,6,6],
    mlp_ratio=2,
    upsampler='pixelshuffle'
).to(device)

swinir_model.load_state_dict(torch.load("best_swinir.pth"))
swinir_model.eval()

# ----------------------
# 评价指标
# ----------------------

ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)

def calc_psnr(sr, hr):
    mse = torch.mean((sr-hr)**2)
    return 20*torch.log10(1.0/torch.sqrt(mse))

results = {
    "Bicubic":[0,0],
    "SRCNN":[0,0],
    "EDSR":[0,0],
    "SwinIR":[0,0]
}

# ----------------------
# 评估
# ----------------------

with torch.no_grad():
    for lr, hr, bicubic in val_loader:

        lr = lr.to(device)
        hr = hr.to(device)
        bicubic = bicubic.to(device)

        # SRCNN 需要 bicubic 作为输入（和训练一致）
        srcnn_sr = srcnn_model(bicubic)

        edsr_sr = edsr_model(lr)
        swinir_sr = swinir_model(lr)

        models = {
            "Bicubic":bicubic,
            "SRCNN":srcnn_sr,
            "EDSR":edsr_sr,
            "SwinIR":swinir_sr
        }

        for name, sr in models.items():

            results[name][0]+=calc_psnr(sr,hr).item()
            results[name][1]+=ssim_metric(sr,hr).item()

for k in results:
    results[k][0]/=len(val_loader)
    results[k][1]/=len(val_loader)

print("\n===== Evaluation Result =====\n")
print("Model        PSNR        SSIM")
print("--------------------------------")

for k,v in results.items():
    print(f"{k:<10}  {v[0]:.2f}      {v[1]:.4f}")
