"""
Classical (non-deep-learning) forensic analysis of a single image.

Usage:
    pip install numpy "opencv-python<5" pillow matplotlib
    python analyze_image.py path/to/image.jpg

Outputs:
    <name>_report.png   visual panels (ELA, spectrum, noise, face box)
    <name>_features.json numeric features (reuse these to train a classifier later)

NOTE: These are heuristic indicators, not a verdict. Thresholds are
uncalibrated starting points. Calibrate them on a labeled dataset.
"""
import io
import json
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ExifTags


# ---------- 1. Error Level Analysis ----------
def ela(pil_img, quality=90, scale=20):
    buf = io.BytesIO()
    pil_img.convert("RGB").save(buf, "JPEG", quality=quality)
    buf.seek(0)
    resaved = Image.open(buf).convert("RGB")
    diff = np.abs(
        np.asarray(pil_img.convert("RGB"), dtype=np.float32)
        - np.asarray(resaved, dtype=np.float32)
    )
    diff_vis = np.clip(diff * scale, 0, 255).astype(np.uint8)
    return diff, diff_vis


# ---------- 2. Frequency analysis ----------
def spectrum(gray):
    f = np.fft.fftshift(np.fft.fft2(gray.astype(np.float32)))
    mag = np.log1p(np.abs(f))
    h, w = gray.shape
    y, x = np.indices((h, w))
    r = np.hypot(x - w // 2, y - h // 2).astype(int)
    radial = np.bincount(r.ravel(), mag.ravel()) / np.maximum(np.bincount(r.ravel()), 1)
    radial = radial[: min(h, w) // 2]
    return mag, radial


def high_freq_ratio(radial):
    n = len(radial)
    low, high = radial[: n // 4].sum(), radial[3 * n // 4 :].sum()
    return float(high / (low + 1e-8))


# ---------- 3. Noise residual ----------
def noise_residual(gray):
    denoised = cv2.medianBlur(gray, 3)
    return gray.astype(np.float32) - denoised.astype(np.float32)


# ---------- 4. Face detection ----------
def detect_face(bgr):
    try:
        cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
    except (AttributeError, cv2.error):
        print("Face detection unavailable (install opencv-python<5). Skipping face checks.")
        return None
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
    if len(faces) == 0:
        return None
    return max(faces, key=lambda b: b[2] * b[3])  # largest face


# ---------- 5. Metadata ----------
def read_exif(pil_img):
    try:
        raw = pil_img.getexif()
        return {ExifTags.TAGS.get(k, k): str(v) for k, v in raw.items()}
    except Exception:
        return {}


# ---------- Main ----------
def analyze(path):
    pil = Image.open(path)
    bgr = cv2.cvtColor(np.asarray(pil.convert("RGB")), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    feats = {"file": str(path), "size": list(pil.size), "format": pil.format}

    # ELA
    ela_raw, ela_vis = ela(pil)
    feats["ela_mean"] = float(ela_raw.mean())
    feats["ela_std"] = float(ela_raw.std())
    feats["ela_max"] = float(ela_raw.max())

    # Frequency
    mag, radial = spectrum(gray)
    feats["high_freq_ratio"] = high_freq_ratio(radial)

    # Noise
    resid = noise_residual(gray)
    feats["noise_std"] = float(resid.std())

    # Sharpness
    feats["laplacian_var"] = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # Face vs background consistency
    box = detect_face(bgr)
    feats["face_found"] = box is not None
    if box is not None:
        x, y, w, h = [int(v) for v in box]
        mask = np.zeros(gray.shape, bool)
        mask[y : y + h, x : x + w] = True
        feats["face_noise_std"] = float(resid[mask].std())
        feats["bg_noise_std"] = float(resid[~mask].std())
        feats["face_bg_noise_ratio"] = feats["face_noise_std"] / (
            feats["bg_noise_std"] + 1e-8
        )
        feats["face_laplacian_var"] = float(
            cv2.Laplacian(gray[y : y + h, x : x + w], cv2.CV_64F).var()
        )
        feats["face_bg_ela_ratio"] = float(
            ela_raw[mask].mean() / (ela_raw[~mask].mean() + 1e-8)
        )

    # Metadata
    exif = read_exif(pil)
    feats["has_exif"] = len(exif) > 0
    feats["exif_software"] = exif.get("Software")

    # Heuristic flags (uncalibrated)
    flags = []
    if not feats["has_exif"]:
        flags.append("No EXIF metadata (common for generated or re-saved images)")
    if feats["exif_software"]:
        flags.append(f"Editing software in EXIF: {feats['exif_software']}")
    if feats["high_freq_ratio"] > 1.0:
        flags.append("Unusually strong high-frequency energy (possible GAN upsampling artifacts)")
    if feats["noise_std"] < 1.5:
        flags.append("Very low sensor-like noise (overly smooth image)")
    if box is not None:
        r = feats["face_bg_noise_ratio"]
        if r < 0.6 or r > 1.6:
            flags.append(f"Face and background noise differ (ratio {r:.2f})")
        if feats["face_bg_ela_ratio"] > 1.5 or feats["face_bg_ela_ratio"] < 0.6:
            flags.append(f"Face region compresses differently from background (ELA ratio {feats['face_bg_ela_ratio']:.2f})")
    else:
        flags.append("No frontal face detected: face-based checks skipped")
    feats["flags"] = flags

    # Visual report
    annotated = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).copy()
    if box is not None:
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (255, 0, 0), 3)

    fig, ax = plt.subplots(2, 3, figsize=(15, 9))
    ax[0, 0].imshow(annotated); ax[0, 0].set_title("Input + detected face")
    ax[0, 1].imshow(ela_vis); ax[0, 1].set_title("Error Level Analysis (x20)")
    ax[0, 2].imshow(np.clip(np.abs(resid) * 15, 0, 255), cmap="gray"); ax[0, 2].set_title("Noise residual")
    ax[1, 0].imshow(mag, cmap="inferno"); ax[1, 0].set_title("FFT log-magnitude")
    ax[1, 1].plot(radial); ax[1, 1].set_title("Radial spectrum profile")
    ax[1, 1].set_xlabel("Frequency radius"); ax[1, 1].set_ylabel("Mean log magnitude")
    ax[1, 2].axis("off")
    ax[1, 2].text(0, 1, "Indicators:\n\n" + ("\n\n".join("- " + f for f in flags) if flags else "None triggered"),
                  va="top", wrap=True, fontsize=9)
    for a in (ax[0, 0], ax[0, 1], ax[0, 2], ax[1, 0]):
        a.axis("off")
    plt.tight_layout()

    stem = Path(path).with_suffix("")
    plt.savefig(f"{stem}_report.png", dpi=120)
    with open(f"{stem}_features.json", "w") as fh:
        json.dump(feats, fh, indent=2)

    print(json.dumps(feats, indent=2))
    print(f"\nSaved: {stem}_report.png and {stem}_features.json")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python analyze_image.py path/to/image.jpg")
    analyze(sys.argv[1])