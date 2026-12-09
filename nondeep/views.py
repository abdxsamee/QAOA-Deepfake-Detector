import logging
import os
import tempfile
from pathlib import Path

import joblib
from django.conf import settings
from django.shortcuts import render
from django.views.decorators.http import require_http_methods

from detector.services.features import extract_features
from .analysis import analyze_image as run_analysis
from .storage import save_result
from nondeep.forms import ImageUploadForm

log = logging.getLogger(__name__)

MODEL_FILES = ("trained_model_normal.joblib", "trained_model_stage2.joblib")


def _get_flags(result):
    flags = result.get("flags") if isinstance(result, dict) else getattr(result, "flags", [])
    return list(flags or [])


def model_fake_probability(upload):
    """Use the trained model from the Normal / InceRestV1 pages. Returns 0-1 or None."""
    model_path = next((settings.BASE_DIR / n for n in MODEL_FILES
                       if (settings.BASE_DIR / n).exists()), None)
    if model_path is None:
        return None
    tmp = None
    try:
        upload.seek(0)
        suffix = Path(upload.name).suffix or ".png"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
            for chunk in upload.chunks():
                f.write(chunk)
            tmp = f.name
        model = joblib.load(model_path)
        vector = extract_features(tmp).reshape(1, -1)
        scaled = model["scaler"].transform(vector)
        probs = model["classifier"].predict_proba(scaled[:, model["selected"]])[0]
        return float(probs[1])
    except Exception:
        log.exception("Model prediction failed")
        return None
    finally:
        upload.seek(0)
        if tmp and os.path.exists(tmp):
            os.remove(tmp)


def build_verdict(upload, result):
    flags = _get_flags(result)
    no_exif = any("exif" in f.lower() for f in flags)
    fake_p = model_fake_probability(upload)

    notes = []
    if no_exif:
        notes.append("No camera information found (this is common for screenshots and "
                     "photos shared through WhatsApp or Instagram, so it is not proof of anything).")

    if fake_p is not None:
        pct_fake, pct_real = round(fake_p * 100), round((1 - fake_p) * 100)
        if fake_p > 0.60:
            return {"css": "bad", "icon": "❌", "title": "Likely AI-GENERATED",
                    "text": f"The model estimates {pct_fake}% chance this image is AI-generated.",
                    "reasons": notes}
        if fake_p < 0.40:
            return {"css": "ok", "icon": "✅", "title": "Looks like a REAL photo",
                    "text": f"The model estimates {pct_real}% chance this image is real.",
                    "reasons": notes}
        return {"css": "warn", "icon": "❔", "title": "Not sure",
                "text": f"The model cannot decide ({pct_fake}% AI / {pct_real}% real).",
                "reasons": notes}

    # No trained model available: be cautious, never call it fake from one weak sign.
    other_flags = [f for f in flags if "exif" not in f.lower()]
    if len(other_flags) >= 2:
        return {"css": "bad", "icon": "❌", "title": "Possibly FAKE or EDITED",
                "text": f"{len(other_flags)} warning signs were found in this image.",
                "reasons": notes + other_flags}
    return {"css": "warn", "icon": "❔", "title": "Not sure",
            "text": "Not enough evidence either way. Train the model on the Normal page "
                    "for a more reliable answer.",
            "reasons": notes + other_flags}


@require_http_methods(["GET", "POST"])
def analyze_image_upload(request):
    result, saved, error, verdict = None, None, None, None
    if request.method == "POST":
        form = ImageUploadForm(request.POST, request.FILES)
        if form.is_valid():
            upload = form.cleaned_data["image"]
            try:
                result = run_analysis(upload)
                verdict = build_verdict(upload, result)
            except Exception:
                log.exception("Image analysis failed")
                error = "Could not analyze this image. Try a different file."
            if result:
                try:
                    saved = save_result(upload, result)
                except OSError:
                    log.exception("Saving results failed")
                    error = "Analysis finished but results could not be saved to disk."
    else:
        form = ImageUploadForm()
    return render(
        request,
        "nondeep/analyze_image.html",
        {"form": form, "result": result, "saved": saved,
         "error": error, "verdict": verdict},
    )