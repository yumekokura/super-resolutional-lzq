from django.contrib import admin
from .models import SRRecord


@admin.register(SRRecord)
class SRRecordAdmin(admin.ModelAdmin):
    list_display = (
        "id",
        "user",
        "selected_model",
        "created_at",
        "psnr_srcnn",
        "psnr_edsr",
        "psnr_swinir",
    )
    list_filter = ("selected_model", "created_at", "user")
    search_fields = ("user__username", "id")
