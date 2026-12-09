"""Hybrid head: blend the QAOA + attention model with classifiers that see ALL features.

Why: QAOA can only keep a few hundred features, which throws away signal (e.g. 200 of 2240 features: 81%,
while logistic regression on all 2240 reaches 91%). The hybrid keeps the QAOA + attention path and adds

    * a logistic regression on every feature (linear), and
    * optionally a small MLP on every feature (non-linear; can combine features the linear model cannot),

and averages their probabilities:  p = w_att * p_attention + w_lr * p_logreg + w_mlp * p_mlp.
The weights come from a grid search on the validation split (never the test split).
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss


# ------------------------------------------------------------------ logistic regression
def fit_logreg(X: np.ndarray, y: np.ndarray, C: float = 1.0):
    """Fit on standardised features. Returns (coef[float32, n_features], intercept[float])."""
    clf = LogisticRegression(C=C, max_iter=2000).fit(X, y)
    return clf.coef_[0].astype(np.float32), float(clf.intercept_[0])


def logreg_probs(X: np.ndarray, coef: np.ndarray, intercept: float) -> np.ndarray:
    """(N, 2) probabilities in the project's class order [fake, real]."""
    z = X.astype(np.float32) @ coef + intercept
    p_real = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
    return np.stack([1.0 - p_real, p_real], axis=1)


# ------------------------------------------------------------------ MLP head
def fit_mlp(Xtr, ytr, Xva, yva, hidden=256, dropout=0.3, in_dropout=0.1, epochs=80, lr=1e-3,
            weight_decay=1e-2, patience=10, batch=128, seed=0):
    """One-hidden-layer MLP on all standardised features, early-stopped on validation log loss.

    Returns plain tensors {w1, b1, w2, b2} (saved inside model.pt, evaluated with `mlp_probs`).
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    Xt = torch.from_numpy(np.ascontiguousarray(Xtr, dtype=np.float32))
    yt = torch.from_numpy(np.asarray(ytr)).long()
    Xv = torch.from_numpy(np.ascontiguousarray(Xva, dtype=np.float32))
    yv = torch.from_numpy(np.asarray(yva)).long()

    net = nn.Sequential(nn.Dropout(in_dropout), nn.Linear(Xt.shape[1], hidden), nn.ReLU(),
                        nn.Dropout(dropout), nn.Linear(hidden, 2))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)

    best, best_state, bad = float("inf"), None, 0
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(Xt), generator=gen)
        for i in range(0, len(Xt), batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss_fn(net(Xt[idx]), yt[idx]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            val_loss = F.cross_entropy(net(Xv), yv).item()
        if val_loss < best - 1e-4:
            best, bad = val_loss, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    return {"w1": net[1].weight.detach().clone(), "b1": net[1].bias.detach().clone(),
            "w2": net[4].weight.detach().clone(), "b2": net[4].bias.detach().clone()}


def mlp_probs(X: np.ndarray, p: dict) -> np.ndarray:
    """(N, 2) probabilities [fake, real] from the tensors returned by `fit_mlp`."""
    h = np.maximum(X.astype(np.float32) @ p["w1"].numpy().T + p["b1"].numpy(), 0.0)
    z = h @ p["w2"].numpy().T + p["b2"].numpy()
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


# ------------------------------------------------------------------ blending
def combine(weights: dict, p_att, p_lr, p_mlp=None) -> np.ndarray:
    out = weights["att"] * p_att + weights["lr"] * p_lr
    if p_mlp is not None and weights.get("mlp", 0.0) > 0:
        out = out + weights["mlp"] * p_mlp
    return out


def choose_weights(p_att_val, p_lr_val, p_mlp_val, y_val, step: int = 10) -> dict:
    """Weights (summing to 1) with the lowest validation log loss, searched on a 1/step grid."""
    best_w, best = {"att": 0.5, "lr": 0.5, "mlp": 0.0}, np.inf
    for a in range(step + 1):
        for l in range(step + 1 - a):
            m = step - a - l
            if p_mlp_val is None and m:
                continue
            w = {"att": a / step, "lr": l / step, "mlp": m / step}
            p = np.clip(combine(w, p_att_val, p_lr_val, p_mlp_val), 1e-7, 1 - 1e-7)
            loss = log_loss(y_val, p / p.sum(axis=1, keepdims=True), labels=[0, 1])
            if loss < best:
                best_w, best = w, loss
    return best_w


def build_hybrid(Xtr, ytr, Xva, yva, Xte, p_att_val, p_att_te, lr_c=1.0, use_mlp=True):
    """Fit the heads on the standardised features and pick the blend weights on the validation split."""
    coef, intercept = fit_logreg(Xtr, ytr, lr_c)
    p_lr_val, p_lr_te = logreg_probs(Xva, coef, intercept), logreg_probs(Xte, coef, intercept)
    mlp = p_mlp_val = p_mlp_te = None
    if use_mlp:
        mlp = fit_mlp(Xtr, ytr, Xva, yva)
        p_mlp_val, p_mlp_te = mlp_probs(Xva, mlp), mlp_probs(Xte, mlp)
    weights = choose_weights(p_att_val, p_lr_val, p_mlp_val, yva)
    return {
        "coef": coef, "intercept": intercept, "mlp": mlp, "weights": weights,
        "p_lr_te": p_lr_te, "p_mlp_te": p_mlp_te,
        "p_hybrid_te": combine(weights, p_att_te, p_lr_te, p_mlp_te),
    }


def checkpoint_entry(h: dict) -> dict:
    """What gets stored under ckpt['hybrid'] (tensors/floats only, so torch.load(weights_only=True) works)."""
    import torch

    entry = {"weight": h["weights"]["att"],  # kept for older readers: attention share
             "coef": torch.from_numpy(h["coef"]), "intercept": float(h["intercept"]),
             "weights": h["weights"]}
    if h["mlp"] is not None:
        entry["mlp"] = h["mlp"]
    return entry
