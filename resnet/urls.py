from django.urls import path
from .views import *

urlpatterns = [
    path("resnet-image/", resnet_image_upload, name="resnet_image_upload"),
    path("video/", resnet_video_upload, name="resnet_video_upload"),
    # ...your other existing routes, e.g. api/predict/
]