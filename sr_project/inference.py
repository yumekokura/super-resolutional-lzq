import os
import sys
import torch
import cv2
import numpy as np
from torchvision import transforms
from torchvision.transforms.functional import resize
from PIL import Image
from tqdm import tqdm

# 导入模型
from torchsr.models import edsr
from train_srcnn import SRCNN

sys.path.append("SwinIR")
from models.network_swinir import SwinIR

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

scale = 2

hr_dir = "data/DIV2K_valid_HR"

result_dir = "results"
os.makedirs(result_dir, exist_ok=True)
os.makedirs(f"{result_dir}/srcnn", exist_ok=True)
os.makedirs(f"{result_dir}/edsr", exist_ok=True)
os.makedirs(f"{result_dir}/swinir", exist_ok=True)

transform = transforms.ToTensor()

# ----------------------
# 加载模型
# ----------------------

srcnn_model = SRCNN().to(device)
srcnn_model.load_state_dict(torch.load("best_srcnn.pth"))
srcnn_model.eval()

edsr_model = edsr(scale=scale).to(device)
edsr_model.load_state_dict(torch.load("best_edsr.pth"))
edsr_model.eval()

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
# 推理
# ----------------------

files = sorted([x for x in os.listdir(hr_dir) if x.endswith(".png")])

for name in tqdm(files):

    hr_path = os.path.join(hr_dir,name)

    hr = Image.open(hr_path).convert("RGB")
    hr = transform(hr)

    lr = resize(hr,[hr.shape[1]//scale, hr.shape[2]//scale])
    bicubic = resize(lr,[hr.shape[1],hr.shape[2]])

    lr = lr.unsqueeze(0).to(device)
    bicubic = bicubic.unsqueeze(0).to(device)

    with torch.no_grad():

        srcnn_sr = srcnn_model(bicubic)
        edsr_sr = edsr_model(lr)
        swinir_sr = swinir_model(lr)

    def save_img(tensor,path):

        img = tensor.squeeze().cpu().clamp(0,1).numpy()
        img = np.transpose(img,(1,2,0))
        img = (img*255).astype(np.uint8)
        img = cv2.cvtColor(img,cv2.COLOR_RGB2BGR)

        cv2.imwrite(path,img)

    save_img(srcnn_sr,f"{result_dir}/srcnn/{name}")
    save_img(edsr_sr,f"{result_dir}/edsr/{name}")
    save_img(swinir_sr,f"{result_dir}/swinir/{name}")

print("推理完成")
