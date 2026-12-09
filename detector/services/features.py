"""Twelve deterministic handcrafted image descriptors for the Stage 2 QAOA study.
These are exploratory forensic descriptors, not a validated AI-image detector.
"""
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter, ImageStat

FEATURE_NAMES = [
    "mean_brightness", "brightness_std", "saturation", "edge_density",
    "high_frequency_ratio", "colorfulness", "saturation_std",
    "channel_mean_spread", "grayscale_entropy", "local_contrast",
    "jpeg_blockiness", "grayscale_skewness",
]

def _entropy(gray_u8):
    hist = np.bincount(gray_u8.ravel(), minlength=256).astype(float)
    p = hist[hist > 0] / hist.sum()
    return float(-(p * np.log2(p)).sum() / 8.0)

def extract_features(image_path):
    im = Image.open(image_path).convert("RGB").resize((128, 128))
    rgb = np.asarray(im, dtype=np.float32) / 255.0
    gray_im = im.convert("L")
    gray_u8 = np.asarray(gray_im, dtype=np.uint8)
    gray = gray_u8.astype(np.float32) / 255.0
    hsv = im.convert("HSV")
    hsv_arr = np.asarray(hsv, dtype=np.float32) / 255.0
    channel_means = rgb.mean(axis=(0, 1))
    saturation = float(hsv_arr[:, :, 1].mean())
    saturation_std = float(hsv_arr[:, :, 1].std())
    edges = np.asarray(gray_im.filter(ImageFilter.FIND_EDGES), dtype=np.float32) / 255.0
    fft = np.abs(np.fft.fftshift(np.fft.fft2(gray)))
    h, w = fft.shape
    yy, xx = np.ogrid[:h, :w]
    radius = np.sqrt((yy-h/2)**2 + (xx-w/2)**2)
    high = float(fft[radius > 0.28 * max(h, w)].mean())
    high_ratio = high / (float(fft.mean()) + 1e-9)
    pixels = rgb.reshape(-1, 3)
    rg = pixels[:, 0] - pixels[:, 1]
    yb = 0.5 * (pixels[:, 0] + pixels[:, 1]) - pixels[:, 2]
    colorfulness = float(np.sqrt(rg.var() + yb.var()) + 0.3*np.sqrt(rg.mean()**2 + yb.mean()**2))
    # Mean absolute adjacent-pixel difference as a simple local-contrast descriptor.
    local_contrast = float((np.abs(gray[:, 1:] - gray[:, :-1]).mean() + np.abs(gray[1:, :] - gray[:-1, :]).mean()) / 2)
    # JPEG 8-pixel boundary discontinuity relative to non-boundary discontinuity.
    dx = np.abs(gray[:, 1:] - gray[:, :-1])
    dy = np.abs(gray[1:, :] - gray[:-1, :])
    bx = np.arange(1, gray.shape[1]) % 8 == 0
    by = np.arange(1, gray.shape[0]) % 8 == 0
    boundary = np.concatenate([dx[:, bx].ravel(), dy[by, :].ravel()])
    nonboundary = np.concatenate([dx[:, ~bx].ravel(), dy[~by, :].ravel()])
    jpeg_blockiness = float(boundary.mean() / (nonboundary.mean() + 1e-8)) if boundary.size else 0.0
    centered = gray - gray.mean()
    skewness = float(np.mean(centered**3) / (gray.std()**3 + 1e-8))
    values = [
        float(gray.mean()), float(gray.std()), saturation,
        float(edges.mean()), min(1.0, high_ratio), min(1.0, colorfulness),
        saturation_std, float(channel_means.max() - channel_means.min()),
        _entropy(gray_u8), local_contrast, min(5.0, jpeg_blockiness) / 5.0,
        float(np.clip(skewness, -5, 5) / 5.0),
    ]
    return np.asarray(values, dtype=float)
