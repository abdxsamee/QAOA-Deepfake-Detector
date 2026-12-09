"""Classical forensic analysis of one image, returning data for a Django template."""
import base64
import io

import cv2
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import ExifTags, Image


def _data_uri(arr, max_side=600):
    """numpy uint8 array (H,W) or (H,W,3) -> base64 PNG data URI, downscaled for display."""
    img = Image.fromarray(arr)
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _ela(pil_img, quality=90, scale=20):
    buf = io.BytesIO()
    pil_img.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    resaved = Image.open(buf).convert("RGB")
    diff = np.abs(np.asarray(pil_img, np.float32) - np.asarray(resaved, np.float32))
    return diff, np.clip(diff * scale, 0, 255).astype(np.uint8)


def _spectrum(gray):
    f = np.fft.fftshift(np.fft.fft2(gray.astype(np.float32)))
    mag = np.log1p(np.abs(f))
    h, w = gray.shape
    y, x = np.indices((h, w))
    r = np.hypot(x - w // 2, y - h // 2).astype(int)
    radial = np.bincount(r.ravel(), mag.ravel()) / np.maximum(np.bincount(r.ravel()), 1)
    return mag, radial[: min(h, w) // 2]


def _radial_plot(radial):
    fig = Figure(figsize=(5, 3.2), dpi=100)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    ax.plot(radial)
    ax.set_xlabel("Frequency radius")
    ax.set_ylabel("Mean log magnitude")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _detect_face(bgr):
    try:
        cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
    except (AttributeError, cv2.error):
        return None, False  # detector unavailable (e.g. OpenCV 5)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
    if len(faces) == 0:
        return None, True
    return max(faces, key=lambda b: b[2] * b[3]), True


def analyze_image(file_obj):
    """Analyze an uploaded file object. Returns {'metrics': [...], 'flags': [...], 'panels': {...}}."""
    pil_orig = Image.open(file_obj)
    fmt = pil_orig.format
    exif = {}
    try:
        exif = {ExifTags.TAGS.get(k, k): str(v) for k, v in pil_orig.getexif().items()}
    except Exception:
        pass

    pil = pil_orig.convert("RGB")
    rgb = np.asarray(pil)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    f = {}
    ela_raw, ela_vis = _ela(pil)
    f["ela_mean"], f["ela_std"], f["ela_max"] = ela_raw.mean(), ela_raw.std(), ela_raw.max()

    mag, radial = _spectrum(gray)
    n = len(radial)
    f["high_freq_ratio"] = radial[3 * n // 4:].sum() / (radial[: n // 4].sum() + 1e-8)

    resid = gray.astype(np.float32) - cv2.medianBlur(gray, 3).astype(np.float32)
    f["noise_std"] = resid.std()
    f["laplacian_var"] = cv2.Laplacian(gray, cv2.CV_64F).var()

    box, detector_ok = _detect_face(bgr)
    annotated = rgb.copy()
    if box is not None:
        x, y, w, h = [int(v) for v in box]
        mask = np.zeros(gray.shape, bool)
        mask[y:y + h, x:x + w] = True
        f["face_bg_noise_ratio"] = resid[mask].std() / (resid[~mask].std() + 1e-8)
        f["face_bg_ela_ratio"] = ela_raw[mask].mean() / (ela_raw[~mask].mean() + 1e-8)
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (255, 0, 0), max(2, rgb.shape[1] // 200))

    flags = []
    if not exif:
        flags.append("No EXIF metadata (common for generated or re-saved images).")
    if exif.get("Software"):
        flags.append(f"Editing software recorded in EXIF: {exif['Software']}.")
    if f["high_freq_ratio"] > 1.0:
        flags.append("Unusually strong high-frequency energy (possible GAN upsampling artifacts).")
    if f["noise_std"] < 1.5:
        flags.append("Very low sensor-like noise (image is unusually smooth).")
    if box is not None:
        r = f["face_bg_noise_ratio"]
        if r < 0.6 or r > 1.6:
            flags.append(f"Face and background noise levels differ (ratio {r:.2f}).")
        e = f["face_bg_ela_ratio"]
        if e < 0.6 or e > 1.5:
            flags.append(f"Face region compresses differently from background (ELA ratio {e:.2f}).")
    elif detector_ok:
        flags.append("No frontal face detected; face-based checks were skipped.")
    else:
        flags.append("Face detector unavailable (install opencv-python<5); face-based checks skipped.")

    labels = {
        "ela_mean": "ELA mean", "ela_std": "ELA std", "ela_max": "ELA max",
        "high_freq_ratio": "High-frequency ratio", "noise_std": "Noise residual std",
        "laplacian_var": "Sharpness (Laplacian var)",
        "face_bg_noise_ratio": "Face/background noise ratio",
        "face_bg_ela_ratio": "Face/background ELA ratio",
    }
    metrics = [(labels[k], f"{float(v):.3f}") for k, v in f.items()]
    metrics = [("Format", fmt or "unknown"), ("Size", f"{pil.width} x {pil.height}")] + metrics

    spec = (mag - mag.min()) / (np.ptp(mag) + 1e-8)
    spec_img = (cv2.applyColorMap((spec * 255).astype(np.uint8), cv2.COLORMAP_INFERNO))
    spec_img = cv2.cvtColor(spec_img, cv2.COLOR_BGR2RGB)

    panels = {
        "Input" + (" + detected face" if box is not None else ""): _data_uri(annotated),
        "Error Level Analysis (x20)": _data_uri(ela_vis),
        "Noise residual": _data_uri(np.clip(np.abs(resid) * 15, 0, 255).astype(np.uint8)),
        "FFT log-magnitude": _data_uri(spec_img),
        "Radial spectrum profile": _radial_plot(radial),
    }
    return {"metrics": metrics, "flags": flags, "panels": panels}