from django.urls import path
from .views import (
    index,
    super_resolution,
    register_view,
    login_view,
    logout_view,
    history_view,
    detail_view,
    delete_record_view,
)

urlpatterns = [
    # 首页
    path("", index, name="index"),

    # 超分 API
    path("api/sr/", super_resolution, name="super_resolution"),

    # 用户系统
    path("register/", register_view, name="register"),
    path("login/", login_view, name="login"),
    path("logout/", logout_view, name="logout"),

    # 历史记录
    path("history/", history_view, name="history"),
    path("detail/<int:record_id>/", detail_view, name="detail"),
    path("delete/<int:record_id>/", delete_record_view, name="delete_record"),
]
