import base64
import io
import logging
import os
import tempfile

import cv2
import numpy as np

from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_POST
from PIL import Image, ImageOps

from .forms import ImageUploadForm, VideoUploadForm
from .ml.predictor import get_predictor, load_metrics, model_ready
from .ml.video_predictor import get_video_predictor, load_video_metrics, video_model_ready

log = logging.getLogger(__name__)

NOT_READY_MSG = "The model has not been trained yet. Run `python train_model.py` first."


def _analyze(uploaded):
    """Run the model on an uploaded file -> (result dict, base64 preview)."""
    uploaded.seek(0)
    image = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")
    result = get_predictor().predict(image)

    preview = image.copy()
    preview.thumbnail((640, 640))
    buf = io.BytesIO()
    preview.save(buf, format="JPEG", quality=88)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return result, f"data:image/jpeg;base64,{b64}"


def resnet_image_upload(request):
    ready = model_ready()
    ctx = {"form": ImageUploadForm(), "model_ready": ready, "metrics": load_metrics() if ready else None}

    if request.method == "POST":
        form = ImageUploadForm(request.POST, request.FILES)
        ctx["form"] = form
        if not ready:
            ctx["error"] = NOT_READY_MSG
        elif form.is_valid():
            try:
                result, preview = _analyze(form.cleaned_data["image"])
                result["confidence_pct"] = round(result["confidence"] * 100, 1)
                result["real_pct"] = round(result["prob_real"] * 100, 1)
                result["fake_pct"] = round(result["prob_fake"] * 100, 1)
                ctx.update(result=result, preview=preview)
            except Exception:
                log.exception("Prediction failed")
                ctx["error"] = "Could not analyze that image. Please try another file."
    return render(request, "resnet/resnet_image.html", ctx)


@csrf_exempt  # local JSON API (curl / scripts); remove or protect before exposing publicly
@require_POST
def api_predict(request):
    if not model_ready():
        return JsonResponse({"error": NOT_READY_MSG}, status=503)
    form = ImageUploadForm(request.POST, request.FILES)
    if not form.is_valid():
        return JsonResponse({"error": form.errors.get_json_data()}, status=400)
    try:
        result, _ = _analyze(form.cleaned_data["image"])
    except Exception:
        log.exception("Prediction failed")
        return JsonResponse({"error": "Could not analyze image."}, status=500)
    return JsonResponse(result)


# ----------------------------------------------------------------------------- video
MAX_FRAMES = 16
REAL_SHARE, FAKE_SHARE = 0.2, 0.8   # share of frames voting fake: <= REAL_SHARE real, >= FAKE_SHARE fake, else uncertain


def _thumb(image):
    t = image.copy()
    t.thumbnail((200, 200))
    buf = io.BytesIO()
    t.save(buf, format="JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


_FACE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


class NoFaceError(ValueError):
    pass


def _crop_face(bgr, margin=0.3):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    faces = _FACE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])   # largest face
    m = int(margin * max(w, h))
    x0, y0 = max(0, x - m), max(0, y - m)
    x1, y1 = min(bgr.shape[1], x + w + m), min(bgr.shape[0], y + h + m)
    return bgr[y0:y1, x0:x1]


def _analyze_video(uploaded, max_frames=MAX_FRAMES):
    """Sample frames evenly, classify each face crop, and combine the votes into one verdict."""
    suffix = os.path.splitext(uploaded.name)[1].lower() or ".mp4"
    tmp_path, cap = None, None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            for chunk in uploaded.chunks():
                tmp.write(chunk)
            tmp_path = tmp.name

        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            raise ValueError("Could not open video")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        if total <= 0:
            raise ValueError("Video has no readable frames")

        predictor = get_video_predictor()
        indices = np.linspace(0, total - 1, min(max_frames, total)).astype(int)
        frames = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, bgr = cap.read()
            if not ok:
                continue
            crop = _crop_face(bgr)
            if crop is None:
                continue                      # skip frames with no face
            ok2, buf = cv2.imencode(".jpg", crop)   # training frames were JPEG files
            if ok2:
                crop = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            image = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            r = predictor.predict(image)
            frames.append({
                "time": round(idx / fps, 1) if fps else int(idx),
                "prob_fake": float(r["prob_fake"]),
                "fake_pct": round(float(r["prob_fake"]) * 100, 1),
                "thumb": _thumb(image),
            })
        if not frames:
            raise NoFaceError("No face found in the sampled frames")
    finally:
        if cap is not None:
            cap.release()
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)

    probs = np.array([f["prob_fake"] for f in frames])
    share_fake = float(np.mean(probs > 0.5))          # fraction of frames voting fake
    if share_fake >= FAKE_SHARE:
        label = "fake"
    elif share_fake <= REAL_SHARE:
        label = "real"
    else:
        label = "uncertain"
    agree = share_fake if label == "fake" else 1 - share_fake

    return {
        "label": label,
        "confidence_pct": round(agree * 100, 1),
        "fake_pct": round(share_fake * 100, 1),
        "real_pct": round((1 - share_fake) * 100, 1),
        "frames_analyzed": len(frames),
        "fake_frames": int((probs > 0.5).sum()),
        "duration": round(total / fps, 1) if fps else None,
        "frames": frames,
    }


VIDEO_NOT_READY_MSG = ("The video model files were not found in datasets_video_out. "
                       "Run the training and evaluate_video.py first.")


def resnet_video_upload(request):
    ready = video_model_ready()
    ctx = {"form": VideoUploadForm(), "model_ready": ready,
           "metrics": load_video_metrics() if ready else None}
    if request.method == "POST":
        form = VideoUploadForm(request.POST, request.FILES)
        ctx["form"] = form
        if not ready:
            ctx["error"] = VIDEO_NOT_READY_MSG
        elif form.is_valid():
            try:
                ctx["result"] = _analyze_video(form.cleaned_data["video"])
            except NoFaceError:
                ctx["error"] = ("No face detected in this video. This detector is trained "
                                "on faces, so it can't judge other content.")
            except Exception:
                log.exception("Video analysis failed")
                ctx["error"] = "Could not analyze that video. Try a different MP4 file."
    return render(request, "resnet/resnet_video.html", ctx)