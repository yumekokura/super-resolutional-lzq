import sys
import os
import uuid
import time
import torch
import torch.nn as nn
import cv2
from PIL import Image, ImageOps
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from torchvision import transforms
from django.shortcuts import render, redirect, get_object_or_404
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.models import User
from django.contrib.auth.decorators import login_required
import numpy as np

from .models import SRRecord

# -----------------------------
# 路径
# -----------------------------
sys.path.append("/root/super-R/sr_project")
sys.path.append("/root/super-R/sr_project/SwinIR")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.ToTensor()
to_pil = transforms.ToPILImage()

os.makedirs("media", exist_ok=True)

# -----------------------------
# 图片裁剪（保证适配）
# -----------------------------
# -----------------------------
# 补边到指定倍数（不裁剪原图）
# -----------------------------
def pad_to_multiple(img, multiple):
    w, h = img.size
    new_w = ((w + multiple - 1) // multiple) * multiple
    new_h = ((h + multiple - 1) // multiple) * multiple

    if new_w == w and new_h == h:
        return img, (0, 0, w, h)

    new_img = Image.new("RGB", (new_w, new_h))
    new_img.paste(img, (0, 0))
    return new_img, (0, 0, w, h)

# -----------------------------
# SRCNN
# -----------------------------
class SRCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 9, padding=4)
        self.conv2 = nn.Conv2d(64, 32, 5, padding=2)
        self.conv3 = nn.Conv2d(32, 3, 5, padding=2)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.conv3(x)
        return x

# -----------------------------
# 模型加载（只加载一次）
# -----------------------------
models = {}

def load_models():
    global models

    if "srcnn" not in models:
        m = SRCNN()
        m.load_state_dict(torch.load(
            "/root/super-R/sr_project/best_srcnn.pth",
            map_location=device
        ))
        models["srcnn"] = m.to(device).eval()

    if "edsr" not in models:
        from torchsr.models import edsr
        m = edsr(scale=2, pretrained=False)
        m.load_state_dict(torch.load(
            "/root/super-R/sr_project/best_edsr.pth",
            map_location=device
        ))
        models["edsr"] = m.to(device).eval()

    if "swinir" not in models:
        from SwinIR.models.network_swinir import SwinIR

        m = SwinIR(
            upscale=2,
            img_size=96,
            window_size=8,
            img_range=1.0,
            depths=[6, 6, 6, 6],
            embed_dim=60,
            num_heads=[6, 6, 6, 6],
            mlp_ratio=2,
            upsampler='pixelshuffle',
            resi_connection='1conv'
        )

        state_dict = torch.load(
            "/root/super-R/sr_project/best_swinir.pth",
            map_location=device
        )

        state_dict = {k: v for k, v in state_dict.items() if "attn_mask" not in k}
        m.load_state_dict(state_dict, strict=False)

        models["swinir"] = m.to(device).eval()

# -----------------------------
# 计算指标
# -----------------------------
def calc_metrics(hr, sr):
    hr = np.array(hr)
    sr = np.array(sr)

    psnr = peak_signal_noise_ratio(hr, sr, data_range=255)
    ssim = structural_similarity(hr, sr, channel_axis=2, data_range=255)

    return psnr, ssim

def analyze_image_features(img):
    img_np = np.array(img)
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)

    # 纹理复杂度：拉普拉斯方差
    texture_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # 边缘强度：Sobel 梯度均值
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    edge_score = float(np.mean(np.sqrt(sobel_x ** 2 + sobel_y ** 2)))

    # 推荐倍率
    if texture_score > 120 and edge_score > 35:
        recommended_scale = 2
    else:
        recommended_scale = 4

    return round(texture_score, 2), round(edge_score, 2), recommended_scale

def recommend_scale(texture_score, edge_score):
    """
    简单工程化规则：
    - 纹理丰富、边缘强：适合 2×（避免 4× 伪纹理过重）
    - 纹理弱、边缘弱：适合 4×（更适合明显放大）
    """
    if texture_score > 120 and edge_score > 18:
        return 2
    elif texture_score > 70 and edge_score > 12:
        return 2
    else:
        return 4

# -----------------------------
# 最佳模型判断
# -----------------------------
def get_best_model(psnr_dict, ssim_dict):
    candidates = []

    for name in ["srcnn", "edsr", "swinir"]:
        if name in psnr_dict and name in ssim_dict:
            score = psnr_dict[name] * 0.7 + ssim_dict[name] * 100 * 0.3
            candidates.append((name, score))

    if not candidates:
        return "edsr"

    candidates.sort(key=lambda x: x[1], reverse=True)
    return candidates[0][0]

# -----------------------------
# 用户注册
# -----------------------------
def register_view(request):
    if request.method == "POST":
        username = request.POST.get("username", "").strip()
        password = request.POST.get("password", "").strip()
        confirm_password = request.POST.get("confirm_password", "").strip()

        if not username or not password:
            return render(request, "register.html", {"error": "用户名和密码不能为空"})

        if password != confirm_password:
            return render(request, "register.html", {"error": "两次密码不一致"})

        if User.objects.filter(username=username).exists():
            return render(request, "register.html", {"error": "用户名已存在"})

        User.objects.create_user(username=username, password=password)
        return redirect("login")

    return render(request, "register.html")

# -----------------------------
# 用户登录
# -----------------------------
def login_view(request):
    if request.method == "POST":
        username = request.POST.get("username", "").strip()
        password = request.POST.get("password", "").strip()

        user = authenticate(request, username=username, password=password)

        if user is None:
            return render(request, "login.html", {"error": "用户名或密码错误"})

        login(request, user)
        return redirect("index")

    return render(request, "login.html")

# -----------------------------
# 退出登录
# -----------------------------
@login_required
def logout_view(request):
    logout(request)
    return redirect("login")

# -----------------------------
# 超分 API
# -----------------------------
@csrf_exempt
@login_required
def super_resolution(request):
    if request.method != "POST":
        return JsonResponse({"error": "POST required"})

    if "image" not in request.FILES:
        return JsonResponse({"error": "请先上传图片"})

    load_models()

    image = request.FILES["image"]

    # ==============================
    # 读取倍率（1 / 2 / 4）
    # ==============================
    scale_factor = int(request.POST.get("scale", 1))
    if scale_factor not in [1, 2, 4]:
        scale_factor = 1

    ext = os.path.splitext(image.name)[1].lower()
    if ext not in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]:
        ext = ".jpg"

    filename = str(uuid.uuid4()) + ext
    input_path = os.path.join("media", filename)

    with open(input_path, "wb") as f:
        for chunk in image.chunks():
            f.write(chunk)

    try:
        hr = Image.open(input_path).convert("RGB")
    except Exception:
        if os.path.exists(input_path):
            os.remove(input_path)
        return JsonResponse({"error": "图片无法识别"})

    # ==============================
    # 原始尺寸
    # ==============================
    orig_w, orig_h = hr.size
    display_orig_w, display_orig_h = orig_w, orig_h

    if orig_w < 64 or orig_h < 64:
        return JsonResponse({"error": "图片太小"})

    # ==============================
    # 图像分析（用于推荐倍率）
    # ==============================
    texture_score, edge_score, recommended_scale = analyze_image_features(hr)

    # ==============================
    # 防止 2× / 4× OOM
    # ==============================
    MAX_INPUT_SIZE = 800

    if scale_factor in [2, 4]:
        if orig_w > MAX_INPUT_SIZE or orig_h > MAX_INPUT_SIZE:
            ratio = min(MAX_INPUT_SIZE / orig_w, MAX_INPUT_SIZE / orig_h)
            safe_w = int(orig_w * ratio)
            safe_h = int(orig_h * ratio)
            hr = hr.resize((safe_w, safe_h), Image.BICUBIC)

    # ==============================
    # 推理函数（核心统一）
    # ==============================
    def run_model(model_name, input_img):
        model = models[model_name]

        tensor = transform(input_img).unsqueeze(0).to(device).float()

        start = time.time()
        with torch.no_grad():
            out = model(tensor)
        infer_time = int((time.time() - start) * 1000)

        out = out.squeeze(0).cpu().clamp(0, 1)
        img = to_pil(out)

        return img, infer_time

    results = {}
    psnr_dict = {}
    ssim_dict = {}
    time_dict = {}

    # ==============================
    # 三种模式分流
    # ==============================

    # ===== ① 原比例（评估模式）=====
    if scale_factor == 1:
        # 构造 LR
        lr = hr.resize((hr.width // 2, hr.height // 2), Image.BICUBIC)

        # SRCNN 输入（先放大）
        srcnn_input = lr.resize((hr.width, hr.height), Image.BICUBIC)

        # Bicubic
        bicubic = srcnn_input
        bicubic_path = os.path.join("media", "bicubic_" + filename)
        bicubic.save(bicubic_path)

        for name in ["srcnn", "edsr", "swinir"]:

            if name == "srcnn":
                img, t = run_model(name, srcnn_input)
            else:
                img, t = run_model(name, lr)

                # EDSR/SwinIR 输出是2×，统一恢复尺寸
                img = img.resize((hr.width, hr.height), Image.BICUBIC)

            path = os.path.join("media", f"{name}_{filename}")
            img.save(path)

            psnr, ssim = calc_metrics(hr, img)

            results[name] = path
            psnr_dict[name] = round(psnr, 2)
            ssim_dict[name] = round(ssim, 4)
            time_dict[name] = t

        output_w, output_h = display_orig_w, display_orig_h

        best_model = get_best_model(psnr_dict, ssim_dict) or "edsr"

    # ===== ② 2× / 4×（增强模式）=====
    else:
        bicubic = hr
        bicubic_path = os.path.join("media", "bicubic_" + filename)
        bicubic.save(bicubic_path)

        for name in ["srcnn", "edsr", "swinir"]:

            img = hr.copy()
            total_time = 0

            # 多步放大（2× → 4×）
            steps = 1 if scale_factor == 2 else 2

            for _ in range(steps):

                if name == "srcnn":
                    img = img.resize((img.width * 2, img.height * 2), Image.BICUBIC)
                    out, t = run_model(name, img)
                else:
                    out, t = run_model(name, img)

                img = out
                total_time += t

            path = os.path.join("media", f"{name}_{filename}")
            img.save(path)

            results[name] = path
            psnr_dict[name] = None
            ssim_dict[name] = None
            time_dict[name] = total_time

        output_w = display_orig_w * scale_factor
        output_h = display_orig_h * scale_factor

        best_model = "none"

    # ==============================
    # 保存数据库
    # ==============================
    record = SRRecord.objects.create(
        user=request.user,
        original=input_path,
        bicubic=bicubic_path,
        srcnn=results["srcnn"],
        edsr=results["edsr"],
        swinir=results["swinir"],

        selected_model="all",
        best_model=best_model,

        psnr_srcnn=psnr_dict["srcnn"],
        ssim_srcnn=ssim_dict["srcnn"],
        time_srcnn=time_dict["srcnn"],

        psnr_edsr=psnr_dict["edsr"],
        ssim_edsr=ssim_dict["edsr"],
        time_edsr=time_dict["edsr"],

        psnr_swinir=psnr_dict["swinir"],
        ssim_swinir=ssim_dict["swinir"],
        time_swinir=time_dict["swinir"],

        original_width=display_orig_w,
        original_height=display_orig_h,
        output_width=output_w,
        output_height=output_h,
        scale_factor=scale_factor,

        texture_score=texture_score,
        edge_score=edge_score,
        recommended_scale=recommended_scale,
    )

    # ==============================
    # 返回前端
    # ==============================
    return JsonResponse({
        "record_id": record.id,
        "original": "/" + input_path,
        "bicubic": "/" + bicubic_path,
        "srcnn": "/" + results["srcnn"],
        "edsr": "/" + results["edsr"],
        "swinir": "/" + results["swinir"],

        "psnr": psnr_dict,
        "ssim": ssim_dict,
        "time": time_dict,
        "best_model": best_model,

        "original_size": f"{display_orig_w} × {display_orig_h}",
        "output_size": f"{output_w} × {output_h}",
        "scale_factor": scale_factor,

        "texture_score": texture_score,
        "edge_score": edge_score,
        "recommended_scale": recommended_scale
    })

# -----------------------------
# 首页
# -----------------------------
def index(request):
    return render(request, "index.html")

# -----------------------------
# 历史记录
# -----------------------------
@login_required
def history_view(request):
    records = SRRecord.objects.filter(user=request.user).order_by("-created_at")
    return render(request, "history.html", {"records": records})

# -----------------------------
# 详情页
# -----------------------------
@login_required
def detail_view(request, record_id):
    record = get_object_or_404(SRRecord, id=record_id, user=request.user)

    # 兼容旧数据：如果 best_model 为空，动态补算
    if not record.best_model:
        psnr_dict = {
            "srcnn": record.psnr_srcnn or 0,
            "edsr": record.psnr_edsr or 0,
            "swinir": record.psnr_swinir or 0,
        }
        ssim_dict = {
            "srcnn": record.ssim_srcnn or 0,
            "edsr": record.ssim_edsr or 0,
            "swinir": record.ssim_swinir or 0,
        }
        record.best_model = get_best_model(psnr_dict, ssim_dict)
        record.save()

    return render(request, "detail.html", {"record": record})

# -----------------------------
# 删除记录
# -----------------------------
@login_required
def delete_record_view(request, record_id):
    record = get_object_or_404(SRRecord, id=record_id, user=request.user)

    paths = [
        record.original,
        record.bicubic,
        record.srcnn,
        record.edsr,
        record.swinir,
    ]

    for path in paths:
        if path and os.path.exists(path):
            os.remove(path)

    record.delete()

    return redirect("history")