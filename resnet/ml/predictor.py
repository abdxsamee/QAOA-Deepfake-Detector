"""Loads the trained artifacts and classifies a single PIL image."""
from __future__ import annotations

import json
import threading
from pathlib import Path

import torch
from django.conf import settings
from PIL import Image

from .features import FeatureExtractor, get_device
from .quantum_attention import QIAttentionClassifier

_lock = threading.Lock()
_predictor = None


def _artifact_dir() -> Path:
    return Path(settings.ARTIFACT_DIR)


def model_ready() -> bool:
    return (_artifact_dir() / "model.pt").is_file()


def load_metrics() -> dict | None:
    path = _artifact_dir() / "metrics.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return {
            "accuracy_pct": round(data["test"]["accuracy"] * 100, 2),
            "auc": round(data["test"]["auc"], 4),
            "n_selected": data["n_selected_features"],
            "n_candidates": data["qaoa"]["n_candidates"],
            "n_total": data.get("n_total_features", 512),
            "hybrid": data.get("hybrid_weight") is not None,
        }
    except (KeyError, ValueError):
        return None


class DeepfakePredictor:
    def __init__(self, artifact_dir: Path):
        ckpt = torch.load(artifact_dir / "model.pt", map_location="cpu", weights_only=True)
        cfg = ckpt["config"]
        self.class_names = cfg["class_names"]
        self.device = get_device()
        # Models trained before multi-layer features existed have no "feature_mode" -> "last".
        self.extractor = FeatureExtractor(
            self.device, pretrained=cfg["pretrained"], mode=cfg.get("feature_mode", "last")
        )
        self.model = QIAttentionClassifier(
            cfg["n_features"], cfg["dim"], cfg["heads"], cfg["depth"], len(self.class_names), cfg["dropout"],
            cfg.get("token_size", 1),  # models trained before patch tokens existed have no token_size
        ).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self.selected = torch.tensor(ckpt["selected_idx"], dtype=torch.long)
        self.mean = ckpt["mean"]
        self.std = ckpt["std"]
        # Optional hybrid head (older models have none): logistic regression on ALL standardised features.
        h = ckpt.get("hybrid")
        self.hybrid_w = h["weight"] if h else None  # attention share (None = no hybrid)
        self.lr_coef = h["coef"] if h else None
        self.lr_intercept = h["intercept"] if h else None
        # Newer models blend attention + logistic regression + MLP; older ones only the first two.
        self.weights = h.get("weights") if h else None
        self.mlp = h.get("mlp") if h else None

    @torch.no_grad()
    def predict(self, image: Image.Image) -> dict:
        feat = torch.from_numpy(self.extractor.extract_image(image))
        feat_std = (feat - self.mean) / self.std
        x = feat_std[self.selected].unsqueeze(0).to(self.device)
        probs_t = torch.softmax(self.model(x), dim=1)[0].cpu()
        if self.hybrid_w is not None:
            p_real_lr = torch.sigmoid(feat_std @ self.lr_coef + self.lr_intercept)
            p_lr = torch.stack([1 - p_real_lr, p_real_lr])  # class order [fake, real]
            if self.weights is not None:
                w = self.weights
                mixed = w["att"] * probs_t + w["lr"] * p_lr
                if self.mlp is not None and w.get("mlp", 0.0) > 0:
                    z = torch.relu(feat_std @ self.mlp["w1"].T + self.mlp["b1"]) @ self.mlp["w2"].T + self.mlp["b2"]
                    mixed = mixed + w["mlp"] * torch.softmax(z, dim=0)
                probs_t = mixed
            else:  # legacy two-way blend
                probs_t = self.hybrid_w * probs_t + (1 - self.hybrid_w) * p_lr
        probs = probs_t.tolist()
        by_class = dict(zip(self.class_names, probs))
        label = max(by_class, key=by_class.get)
        return {
            "label": label,
            "confidence": by_class[label],
            "prob_real": by_class["real"],
            "prob_fake": by_class["fake"],
        }


def get_predictor() -> DeepfakePredictor:
    global _predictor
    with _lock:
        if _predictor is None:
            _predictor = DeepfakePredictor(_artifact_dir())
        return _predictor
