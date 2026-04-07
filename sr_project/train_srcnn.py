import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.transforms.functional import resize
from PIL import Image
from torchmetrics.image import StructuralSimilarityIndexMeasure
from tqdm import tqdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------------
# SRCNN 模型
# -------------------------

class SRCNN(nn.Module):

    def __init__(self):
        super(SRCNN,self).__init__()

        self.conv1 = nn.Conv2d(3,64,9,padding=4)
        self.conv2 = nn.Conv2d(64,32,5,padding=2)
        self.conv3 = nn.Conv2d(32,3,5,padding=2)

        self.relu = nn.ReLU(inplace=True)

    def forward(self,x):

        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.conv3(x)

        return x


# -------------------------
# 超参数
# -------------------------

scale = 2
epochs = 6
batch_size = 16
lr = 1e-4
patch_size = 96

train_dir = "data/DIV2K_train_HR"
val_dir = "data/DIV2K_valid_HR"


# -------------------------
# 数据集
# -------------------------

class DIV2KDataset(Dataset):

    def __init__(self,root):

        self.files = [
            os.path.join(root,x)
            for x in os.listdir(root)
            if x.endswith(".png")
        ]

        self.transform = transforms.ToTensor()

    def __len__(self):

        return len(self.files)

    def __getitem__(self,idx):

        hr = Image.open(self.files[idx]).convert("RGB")

        # 随机裁剪
        i = torch.randint(0,hr.height-patch_size,(1,)).item()
        j = torch.randint(0,hr.width-patch_size,(1,)).item()

        hr = hr.crop((j,i,j+patch_size,i+patch_size))

        hr = self.transform(hr)

        # 下采样
        lr = resize(hr,[patch_size//scale,patch_size//scale])

        # bicubic 放大
        lr_up = resize(lr,[patch_size,patch_size],interpolation=Image.BICUBIC)

        return lr_up,hr


# -------------------------
# dataloader
# -------------------------

train_loader = DataLoader(
    DIV2KDataset(train_dir),
    batch_size=batch_size,
    shuffle=True
)

val_loader = DataLoader(
    DIV2KDataset(val_dir),
    batch_size=1,
    shuffle=False
)


# -------------------------
# 初始化
# -------------------------

model = SRCNN().to(device)

criterion = nn.MSELoss()

optimizer = optim.Adam(model.parameters(),lr=lr)

ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)


def calc_psnr(sr,hr):

    mse = torch.mean((sr-hr)**2)

    return 20*torch.log10(1.0/torch.sqrt(mse))


best_psnr = 0


# -------------------------
# 训练
# -------------------------

print("开始训练 SRCNN...")

for epoch in range(epochs):

    model.train()

    total_loss = 0

    for lr_up,hr in tqdm(train_loader,desc=f"Epoch {epoch+1}"):

        lr_up = lr_up.to(device)
        hr = hr.to(device)

        sr = model(lr_up)

        loss = criterion(sr,hr)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()


    # -----------------
    # 验证
    # -----------------

    model.eval()

    total_psnr = 0
    total_ssim = 0

    with torch.no_grad():

        for lr_up,hr in val_loader:

            lr_up = lr_up.to(device)
            hr = hr.to(device)

            sr = model(lr_up)

            total_psnr += calc_psnr(sr,hr).item()
            total_ssim += ssim_metric(sr,hr).item()


    avg_psnr = total_psnr/len(val_loader)
    avg_ssim = total_ssim/len(val_loader)

    print(f"Epoch {epoch+1} | PSNR {avg_psnr:.2f} | SSIM {avg_ssim:.4f}")


    if avg_psnr > best_psnr:

        best_psnr = avg_psnr

        torch.save(model.state_dict(),"best_srcnn.pth")

        print(">>> 保存最佳 SRCNN 模型")


print("训练完成")
