from django.contrib import admin
from django.urls import path , include
from django.conf import settings
from django.conf.urls.static import static
from detector import views
urlpatterns = [
    path("admin/", admin.site.urls),

    # Landing page + the two modes
    path("", views.index, name="index"),
    path("incerest/", views.incerest_dashboard, name="incerest"),
    path("nondeep/", include("nondeep.urls")),
    path("resnet/",  include("resnet.urls")),  
    path("normal/", views.normal_dashboard, name="normal"),

    # InceRestV1 (QAOA)
    path("train/", views.train_model, name="train"),
    path("train-stage1/", views.train_stage1, name="train_stage1"),
    path("validate-stage21/", views.validate_stage21, name="validate_stage21"),
    path("validate-stage22/", views.validate_stage22, name="validate_stage22"),
    path("analyze/", views.analyze_pair, name="analyze"),

    # Normal (classical)
    path("normal/train/", views.train_normal, name="train_normal"),
    path("normal/analyze/", views.analyze_normal, name="analyze_normal"),

    # Shared
    path("dataset/manifest.csv", views.download_manifest, name="manifest"),
    path("experiments/<int:experiment_id>/", views.experiment_detail, name="experiment_detail"),
]
if settings.DEBUG:
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)
