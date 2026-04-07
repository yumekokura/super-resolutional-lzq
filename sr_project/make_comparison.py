import os
import cv2
import numpy as np

hr_dir = "data/DIV2K_valid_HR"
results_dir = "results"

save_dir = "comparison"
os.makedirs(save_dir, exist_ok=True)

scale = 2

models = ["srcnn", "edsr", "swinir"]
labels = ["LR", "SRCNN", "EDSR", "SwinIR", "GT"]


def read_img(path):
    return cv2.imread(path)


def make_lr(hr):
    h, w = hr.shape[:2]

    lr = cv2.resize(hr, (w//scale, h//scale), interpolation=cv2.INTER_CUBIC)
    lr_up = cv2.resize(lr, (w, h), interpolation=cv2.INTER_CUBIC)

    return lr_up


def draw_label(img, text):

    img = img.copy()

    cv2.putText(
        img,
        text,
        (10, 30),                      # 左上角位置
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,255,0),                     # 绿色文字
        2,
        cv2.LINE_AA
    )

    return img


files = sorted(os.listdir(hr_dir))[:10]


for name in files:

    hr = read_img(os.path.join(hr_dir, name))

    lr = make_lr(hr)

    images = []

    lr = draw_label(lr, "LR")
    images.append(lr)

    for model in models:

        sr = read_img(os.path.join(results_dir, model, name))

        label = model.upper()

        sr = draw_label(sr, label)

        images.append(sr)

    hr = draw_label(hr, "GT")

    images.append(hr)

    comparison = np.hstack(images)

    cv2.imwrite(os.path.join(save_dir, name), comparison)

print("对比图生成完成")
