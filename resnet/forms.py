from django import forms
from django.conf import settings


class ImageUploadForm(forms.Form):
    image = forms.ImageField(label="Image to check")

    def clean_image(self):
        f = self.cleaned_data["image"]
        limit = settings.MAX_UPLOAD_MB * 1024 * 1024
        if f.size > limit:
            raise forms.ValidationError(f"Image is too large (max {settings.MAX_UPLOAD_MB} MB).")
        return f
    
import os
from django import forms

class VideoUploadForm(forms.Form):
    video = forms.FileField(
        label="Video",
        widget=forms.FileInput(attrs={"accept": "video/*,.mp4,.mov,.avi,.mkv,.webm"}),
    )

    MAX_MB = 100
    ALLOWED = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

    def clean_video(self):
        f = self.cleaned_data["video"]
        ext = os.path.splitext(f.name)[1].lower()
        if ext not in self.ALLOWED:
            raise forms.ValidationError("Use an MP4, MOV, AVI, MKV or WebM video.")
        if f.size > self.MAX_MB * 1024 * 1024:
            raise forms.ValidationError(f"Video must be under {self.MAX_MB} MB.")
        return f
    
