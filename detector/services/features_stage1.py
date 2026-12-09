from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter, ImageStat

FEATURE_NAMES = [
    "mean_brightness", "brightness_std", "saturation",
    "edge_density", "high_frequency_ratio", "colorfulness",
]

def extract_features(image_path):
    """Deterministic handcrafted forensic descriptors; not a deepfake detector."""
    im = Image.open(image_path).convert("RGB").resize((128, 128))
    rgb = np.asarray(im, dtype=np.float32) / 255.0
    gray_im = im.convert("L")
    gray = np.asarray(gray_im, dtype=np.float32) / 255.0
    hsv = im.convert("HSV")
    saturation = float(ImageStat.Stat(hsv).mean[1]) / 255.0
    edges = gray_im.filter(ImageFilter.FIND_EDGES)
    edge_density = float(ImageStat.Stat(edges).mean[0]) / 255.0
    fft = np.abs(np.fft.fftshift(np.fft.fft2(gray)))
    h, w = fft.shape
    yy, xx = np.ogrid[:h, :w]
    radius = np.sqrt((yy-h/2)**2 + (xx-w/2)**2)
    high = float(fft[radius > 0.28 * max(h,w)].mean())
    high_ratio = high / (float(fft.mean()) + 1e-9)
    channels = rgb.reshape(-1, 3)
    rg = channels[:,0] - channels[:,1]
    yb = 0.5*(channels[:,0]+channels[:,1])-channels[:,2]
    colorfulness = float(np.sqrt(rg.var()+yb.var()) + 0.3*np.sqrt(rg.mean()**2+yb.mean()**2))
    values = [
        float(gray.mean()), float(gray.std()), saturation, edge_density,
        min(1.0, high_ratio), min(1.0, colorfulness),
    ]
    return np.asarray(values, dtype=float)
