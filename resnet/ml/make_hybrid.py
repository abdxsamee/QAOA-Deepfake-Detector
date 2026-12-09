#!/usr/bin/env python
"""Turn an ALREADY TRAINED model into a hybrid, without retraining the attention network.

Reads artifacts/model.pt (QAOA selection + attention weights) and the cached features, fits a logistic
regression on all features, picks the blend weight on the validation split, evaluates on the test split and
rewrites model.pt / metrics.json. The original files are kept as model_before_hybrid.pt / metrics_before_hybrid.json.

Use the SAME --feature-mode / --train-per-class / --eval-per-class / --seed as the training run that
produced the cached features, e.g.:

    python make_hybrid.py --feature-mode multi --artifact-dir /opt/deepfake/artifacts
"""
import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import torch

from resnet.ml.hybrid import blend, choose_weight, fit_logreg, logreg_probs
from resnet.ml.quantum_attention import QIAttentionClassifier

BASE_DIR = Path(__file__).resolve().parent


def load_cached(art: Path, name: str, per_class: int, pretrained: bool, feature_mode: str, seed: int):
    tag = "pre" if pretrained else "rand"
    mode = "" if feature_mode == "last" else f"_{feature_mode}"
    path = art / f"features_{name}_{per_class}_{tag}{mode}_s{seed}.npz"
    if not path.is_file():
        raise SystemExit(f"Cached features not found: {path}\n"
                         f"Pass the same --feature-mode/--train-per-class/--eval-per-class/--seed as the training run.")
    d = np.load(path)
    return d["X"], d["y"]


def accuracy_auc(y, p):
    from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score
    pred = p.argmax(1)
    prec, rec, f1, _ = precision_recall_fscore_support(y, pred, average="binary", pos_label=1, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y, pred)), "precision_real": float(prec), "recall_real": float(rec),
        "f1_real": float(f1), "auc": float(roc_auc_score(y, p[:, 1])),
        "confusion_matrix": confusion_matrix(y, pred).tolist(),
    }


def main():
    os.chdir(BASE_DIR)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--artifact-dir", default=str(BASE_DIR / "artifacts"))
    ap.add_argument("--feature-mode", choices=["last", "multi", "multi_freq"], default="last")
    ap.add_argument("--train-per-class", type=int, default=3000)
    ap.add_argument("--eval-per-class", type=int, default=500)
    ap.add_argument("--lr-c", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    art = Path(args.artifact_dir)
    ckpt = torch.load(art / "model.pt", map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    if cfg.get("feature_mode", "last") != args.feature_mode:
        raise SystemExit(f"model.pt was trained with feature mode '{cfg.get('feature_mode', 'last')}', "
                         f"but you passed --feature-mode {args.feature_mode}")

    pre = cfg["pretrained"]
    Xtr, ytr = load_cached(art, "train", args.train_per_class, pre, args.feature_mode, args.seed)
    Xva, yva = load_cached(art, "valid", args.eval_per_class, pre, args.feature_mode, args.seed)
    Xte, yte = load_cached(art, "test", args.eval_per_class, pre, args.feature_mode, args.seed)
    mean, std = ckpt["mean"].numpy(), ckpt["std"].numpy()
    Xtr, Xva, Xte = [(x - mean) / std for x in (Xtr, Xva, Xte)]
    sel = np.array(ckpt["selected_idx"])
    print(f"Loaded model ({len(sel)} selected of {Xtr.shape[1]} features); fitting logistic regression ...")

    model = QIAttentionClassifier(cfg["n_features"], cfg["dim"], cfg["heads"], cfg["depth"],
                                  len(cfg["class_names"]), cfg["dropout"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    @torch.no_grad()
    def att_probs(X):
        t = torch.from_numpy(np.ascontiguousarray(X[:, sel], dtype=np.float32))
        return torch.cat([torch.softmax(model(t[i:i + 64]), 1) for i in range(0, len(t), 64)]).numpy()

    coef, intercept = fit_logreg(Xtr, ytr, args.lr_c)
    p_att_val, p_att_te = att_probs(Xva), att_probs(Xte)
    p_lr_val, p_lr_te = logreg_probs(Xva, coef, intercept), logreg_probs(Xte, coef, intercept)
    w = choose_weight(p_att_val, p_lr_val, yva)

    att_only = accuracy_auc(yte, p_att_te)
    lr_only = accuracy_auc(yte, p_lr_te)
    hybrid = accuracy_auc(yte, blend(p_att_te, p_lr_te, w))

    print("\n================ RESULTS (test split) ================")
    print(f"QAOA + attention only:             acc {att_only['accuracy']:.4f}  AUC {att_only['auc']:.4f}")
    print(f"Logistic regression, all features: acc {lr_only['accuracy']:.4f}  AUC {lr_only['auc']:.4f}")
    print(f"HYBRID (attention weight {w:.2f}):      acc {hybrid['accuracy']:.4f}  AUC {hybrid['auc']:.4f}")
    print(f"  confusion matrix [fake, real]: {hybrid['confusion_matrix']}")

    metrics_path = art / "metrics.json"
    shutil.copy2(art / "model.pt", art / "model_before_hybrid.pt")
    if metrics_path.is_file():
        shutil.copy2(metrics_path, art / "metrics_before_hybrid.json")
    ckpt["hybrid"] = {"weight": w, "coef": torch.from_numpy(coef), "intercept": float(intercept)}
    torch.save(ckpt, art / "model.pt")

    m = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.is_file() else {}
    m.update({"test": hybrid, "test_attention_only": att_only, "hybrid_weight": w,
              "baseline_logreg_all_features": lr_only["accuracy"],
              "n_selected_features": int(len(sel)), "n_total_features": int(Xtr.shape[1]),
              "feature_mode": args.feature_mode})
    m.setdefault("qaoa", {"n_candidates": int(len(sel))})
    metrics_path.write_text(json.dumps(m, indent=2), encoding="utf-8")
    print(f"\nSaved hybrid model + metrics to {art}. Backups: model_before_hybrid.pt, metrics_before_hybrid.json")
    print("Now run:  sudo systemctl restart deepfake")


if __name__ == "__main__":
    main()
