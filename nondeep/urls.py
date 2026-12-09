from django.urls import path

from .views import *

app_name = "nondeep"
urlpatterns = [
    path("analyze-image/", analyze_image_upload, name="analyze_image"),
    ]