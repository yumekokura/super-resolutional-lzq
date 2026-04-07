from django.db import models
from django.contrib.auth.models import User


class SRRecord(models.Model):
    MODEL_CHOICES = [
        ("srcnn", "SRCNN"),
        ("edsr", "EDSR"),
        ("swinir", "SwinIR"),
        ("all", "ALL"),
    ]

    user = models.ForeignKey(
        User,
        on_delete=models.CASCADE,
        related_name="sr_records",
        verbose_name="用户"
    )

    original = models.CharField(max_length=255, verbose_name="原图路径")
    bicubic = models.CharField(max_length=255, verbose_name="Bicubic路径")

    srcnn = models.CharField(max_length=255, null=True, blank=True, verbose_name="SRCNN结果路径")
    edsr = models.CharField(max_length=255, null=True, blank=True, verbose_name="EDSR结果路径")
    swinir = models.CharField(max_length=255, null=True, blank=True, verbose_name="SwinIR结果路径")

    selected_model = models.CharField(
        max_length=20,
        choices=MODEL_CHOICES,
        default="all",
        verbose_name="选择模型"
    )

    best_model = models.CharField(max_length=20, null=True, blank=True, verbose_name="最佳模型")

    # 指标（仅原比例评估模式有效）
    psnr_srcnn = models.FloatField(null=True, blank=True)
    ssim_srcnn = models.FloatField(null=True, blank=True)
    time_srcnn = models.FloatField(null=True, blank=True)

    psnr_edsr = models.FloatField(null=True, blank=True)
    ssim_edsr = models.FloatField(null=True, blank=True)
    time_edsr = models.FloatField(null=True, blank=True)

    psnr_swinir = models.FloatField(null=True, blank=True)
    ssim_swinir = models.FloatField(null=True, blank=True)
    time_swinir = models.FloatField(null=True, blank=True)

    # 图像分析信息
    original_width = models.IntegerField(null=True, blank=True, verbose_name="原图宽度")
    original_height = models.IntegerField(null=True, blank=True, verbose_name="原图高度")

    output_width = models.IntegerField(null=True, blank=True, verbose_name="输出宽度")
    output_height = models.IntegerField(null=True, blank=True, verbose_name="输出高度")

    # 0 = 原比例评估模式，2 = 2×，4 = 4×
    scale_factor = models.IntegerField(default=0, verbose_name="放大倍率")
    texture_score = models.FloatField(null=True, blank=True, verbose_name="纹理复杂度")
    edge_score = models.FloatField(null=True, blank=True, verbose_name="边缘强度")
    recommended_scale = models.IntegerField(null=True, blank=True, verbose_name="推荐倍率")

    created_at = models.DateTimeField(auto_now_add=True, verbose_name="创建时间")

    class Meta:
        ordering = ["-created_at"]
        verbose_name = "超分记录"
        verbose_name_plural = "超分记录"

    def __str__(self):
        return f"{self.user.username} - {self.id} - {self.created_at.strftime('%Y-%m-%d %H:%M:%S')}"