"""Video model: fine-tuned ResNet-18 -> 512-d features -> QAOA-selected subset -> logistic regression.
Falls back to the all-features classifier if the QAOA model has not been trained."""
from __future__ import annotations

import json
import threading
from pathlib import Path

import joblib
import numpy as np
import torch
from django.conf import settings
from PIL import Image
from torch import nn
from torchvision import transforms
from torchvision.models import resnet18

OUT_DIR = Path(settings.BASE_DIR) / "datasets_video_out"
CKPT = OUT_DIR / "resnet18_stage4_best.pt"
CLF_QAOA = OUT_DIR / "video_qaoa_classifier.joblib"
CLF_BASE = OUT_DIR / "video_classifier.joblib"
METRICS_QAOA = OUT_DIR / "video_qaoa_metrics.json"
METRICS_BASE = OUT_DIR / "video_eval_metrics.json"

_lock = threading.Lock()
_predictor = None


def _clf_path() -> Path:
    return CLF_QAOA if CLF_QAOA.is_file() else CLF_BASE


def video_model_ready() -> bool:
    return CKPT.is_file() and _clf_path().is_file()


def load_video_metrics() -> dict | None:
    try:
        if METRICS_QAOA.is_file():
            m = json.loads(METRICS_QAOA.read_text(encoding="utf-8"))
            v = m["video_level"]
            return {"accuracy_pct": round(v["accuracy"] * 100, 1), "auc": v["roc_auc"], "n_videos": v["n"],
                    "n_selected": m["n_selected"], "n_total": m["n_total"]}
        if METRICS_BASE.is_file():
            v = json.loads(METRICS_BASE.read_text(encoding="utf-8"))["video_level"]
            return {"accuracy_pct": round(v["accuracy"] * 100, 1), "auc": v["roc_auc"], "n_videos": v["n"]}
    except (KeyError, ValueError):
        return None
    return None


class VideoPredictor:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        net = resnet18(weights=None)
        net.fc = nn.Linear(net.fc.in_features, 2)            # matches how the checkpoint was saved
        ckpt = torch.load(CKPT, map_location="cpu", weights_only=True)
        net.load_state_dict(ckpt["state_dict"])
        net.fc = nn.Identity()                               # 512-d pooled features, as in training
        self.net = net.to(self.device).eval()

        self.tf = transforms.Compose([
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        bundle = joblib.load(_clf_path())
        self.scaler, self.clf = bundle["scaler"], bundle["classifier"]
        sel = bundle.get("selected")                         # present only for the QAOA model
        self.selected = np.asarray(sel, dtype=int) if sel is not None else None
        self.fake_col = list(self.clf.classes_).index(0)     # training labels: 0 = fake, 1 = real

    @torch.no_grad()
    def predict(self, image: Image.Image) -> dict:
        x = self.tf(image.convert("RGB")).unsqueeze(0).to(self.device)
        emb = self.net(x).cpu().numpy()                      # (1, 512)
        if self.selected is not None:
            emb = emb[:, self.selected]                      # QAOA-selected features
        probs = self.clf.predict_proba(self.scaler.transform(emb))[0]
        p_fake = float(probs[self.fake_col])
        return {"prob_fake": p_fake, "prob_real": 1.0 - p_fake}


def get_video_predictor() -> VideoPredictor:
    global _predictor
    with _lock:
        if _predictor is None:
            _predictor = VideoPredictor()
        return _predictor