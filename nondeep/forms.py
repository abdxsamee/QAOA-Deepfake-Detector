from django import forms
from PIL import Image

MAX_BYTES = 10 * 1024 * 1024
MAX_SIDE = 4096
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}


class ImageUploadForm(forms.Form):
    image = forms.ImageField(label="Image to analyze")

    def clean_image(self):
        f = self.cleaned_data["image"]
        if f.size > MAX_BYTES:
            raise forms.ValidationError("File too large (max 10 MB).")
        f.seek(0)
        img = Image.open(f)
        if img.format not in ALLOWED_FORMATS:
            raise forms.ValidationError("Use a JPEG, PNG or WEBP image.")
        if max(img.size) > MAX_SIDE:
            raise forms.ValidationError(f"Image too large (max {MAX_SIDE}px on a side).")
        f.seek(0)
        return f