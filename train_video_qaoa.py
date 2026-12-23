"""Block-wise QAOA feature selection for the video model (numpy statevector simulation).

512 fine-tuned ResNet-18 features -> 32 blocks of 16 qubits. QAOA keeps KEEP features per block.
All selection uses the TRAIN split only. Evaluation uses the same test split as evaluate_video.py.
Labels follow the project convention: y = 1 real, 0 fake.
"""
import json
import time
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.preprocessing import StandardScaler

NPZ = Path("datasets_video_out/resnet18_finetuned_embeddings.npz")
OUT = Path("datasets_video_out")

BLOCK, KEEP = 16, 4            # qubits per block, features kept per block
P_DEPTH, SEEDS = 2, 3          # QAOA layers, random restarts
SHOTS, MAXITER = 2048, 60
LAMBDA, PENALTY = 0.5, 2.0     # redundancy weight, cardinality penalty
SEED = 42

N = 1 << BLOCK
BITS = ((np.arange(N)[:, None] >> np.arange(BLOCK)) & 1).astype(np.float64)   # all 2^16 bitstrings
WEIGHT = BITS.sum(axis=1)
FEASIBLE = np.flatnonzero(WEIGHT == KEEP)
POW2 = (1 << np.arange(BLOCK)).astype(np.int64)


def mask_of(sel):
    return int(POW2[np.asarray(sel, dtype=int)].sum())


def abs_corr(Z, y):
    yc = (y - y.mean()) / (y.std() + 1e-12)
    return np.abs(Z.T @ yc) / len(y)


def build_qubo(Zb, rb):
    with np.errstate(invalid="ignore", divide="ignore"):
        Q = np.abs(np.corrcoef(Zb, rowvar=False))
    Q = np.nan_to_num(Q)
    np.fill_diagonal(Q, 0.0)
    return rb / (rb.max() + 1e-12), Q


def energies(rel, Q):
    """E(x) = -sum(rel_i x_i) + LAMBDA * sum_{i<j} Q_ij x_i x_j + PENALTY * (sum(x) - KEEP)^2"""
    quad = 0.5 * ((BITS @ Q) * BITS).sum(axis=1)
    return -(BITS @ rel) + LAMBDA * quad + PENALTY * (WEIGHT - KEEP) ** 2


def apply_mixer(psi, beta):
    c, s = np.cos(beta), -1j * np.sin(beta)
    for q in range(BLOCK):
        v = psi.reshape(N >> (q + 1), 2, 1 << q)
        a = v[:, 0, :].copy()
        b = v[:, 1, :]
        v[:, 0, :] = c * a + s * b
        v[:, 1, :] = s * a + c * b


def qaoa_state(theta, En):
    gam, bet = theta[:P_DEPTH], theta[P_DEPTH:]
    psi = np.full(N, 1 / np.sqrt(N), dtype=np.complex128)
    for layer in range(P_DEPTH):
        psi *= np.exp(-1j * gam[layer] * En)
        apply_mixer(psi, bet[layer])
    return psi


def run_qaoa_block(E, rng):
    En = (E - E.mean()) / (E.std() + 1e-12)
    best = None
    for _ in range(SEEDS):
        x0 = np.concatenate([rng.uniform(0, 0.8, P_DEPTH), rng.uniform(0, np.pi / 2, P_DEPTH)])
        res = minimize(lambda th: float(np.dot(np.abs(qaoa_state(th, En)) ** 2, En)),
                       x0, method="COBYLA", options={"maxiter": MAXITER})
        if best is None or res.fun < best[0]:
            best = (res.fun, res.x)
    probs = np.abs(qaoa_state(best[1], En)) ** 2
    probs /= probs.sum()
    samples = rng.choice(N, size=SHOTS, p=probs)
    feas = samples[WEIGHT[samples] == KEEP]
    if len(feas):
        pick = int(feas[np.argmin(E[feas])])
        return np.flatnonzero(BITS[pick]), len(feas) / SHOTS
    marg = probs @ BITS                                   # fallback: top-KEEP marginals
    return np.sort(np.argsort(-marg)[:KEEP]), 0.0


def greedy_block(rel, Q):
    chosen = []
    for _ in range(KEEP):
        cand = [j for j in range(BLOCK) if j not in chosen]
        chosen.append(min(cand, key=lambda j: -rel[j] + LAMBDA * Q[j, chosen].sum()))
    return np.sort(chosen)


def metrics(truth, p):
    pred = (p >= 0.5).astype(int)
    return {"n": int(len(truth)),
            "accuracy": round(float(accuracy_score(truth, pred)), 4),
            "precision": round(float(precision_score(truth, pred, zero_division=0)), 4),
            "recall": round(float(recall_score(truth, pred, zero_division=0)), 4),
            "f1": round(float(f1_score(truth, pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(truth, p)), 4),
            "confusion [[real->real, real->fake],[fake->real, fake->fake]]":
                confusion_matrix(truth, pred, labels=[0, 1]).tolist()}


# ------------------------------------------------------------------ data
d = np.load(NPZ, allow_pickle=True)
X, y = d["X"].astype(float), d["y"].astype(int)                   # y: 1 = real, 0 = fake
split = np.array([str(s).lower() for s in d["split"]])
video = np.array([str(v) for v in d["original_paths"]])
D = X.shape[1]
if D % BLOCK:
    raise SystemExit(f"{D} features is not divisible by BLOCK={BLOCK}")
tr, te = split == "train", split == "test"
Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]
vte = video[te]

scaler_all = StandardScaler().fit(Xtr)
Ztr = scaler_all.transform(Xtr)
rel_all = abs_corr(Ztr, ytr)                                      # relevance, train only

# ------------------------------------------------------------------ QAOA per block
rng = np.random.default_rng(SEED)
n_blocks = D // BLOCK
sel_qaoa, sel_exact, sel_greedy = [], [], []
matches, gaps, feas_fracs = 0, [], []
t0 = time.time()
for b in range(n_blocks):
    cols = np.arange(b * BLOCK, (b + 1) * BLOCK)
    rel, Q = build_qubo(Ztr[:, cols], rel_all[cols])
    E = energies(rel, Q)
    q_loc, frac = run_qaoa_block(E, rng)
    ex_loc = np.flatnonzero(BITS[int(FEASIBLE[np.argmin(E[FEASIBLE])])])
    gr_loc = greedy_block(rel, Q)
    gap = float(E[mask_of(q_loc)] - E[mask_of(ex_loc)])
    matches += int(gap < 1e-9)
    gaps.append(gap)
    feas_fracs.append(frac)
    sel_qaoa += list(cols[q_loc]); sel_exact += list(cols[ex_loc]); sel_greedy += list(cols[gr_loc])
    if (b + 1) % 4 == 0 or b == n_blocks - 1:
        print(f"block {b + 1}/{n_blocks}  ({time.time() - t0:.0f}s)  QAOA matched exact optimum in {matches} blocks so far")

sel_qaoa, sel_exact, sel_greedy = (np.array(sorted(s)) for s in (sel_qaoa, sel_exact, sel_greedy))
K = len(sel_qaoa)
print(f"\nQAOA matched the exact QUBO optimum in {matches} of {n_blocks} blocks | "
      f"mean energy gap {np.mean(gaps):.4f} | mean feasible-shot fraction {np.mean(feas_fracs):.2f}")

# ------------------------------------------------------------------ compare on the same split
def evaluate(cols):
    cols = np.asarray(sorted(cols))
    sc = StandardScaler().fit(Xtr[:, cols])
    clf = LogisticRegression(max_iter=3000, class_weight="balanced", random_state=SEED)
    clf.fit(sc.transform(Xtr[:, cols]), ytr)
    p_fake = clf.predict_proba(sc.transform(Xte[:, cols]))[:, list(clf.classes_).index(0)]
    truth = (yte == 0).astype(int)                                # positive class = fake
    frame = metrics(truth, p_fake)
    by, tv = defaultdict(list), {}
    for v, p, t in zip(vte, p_fake, truth):
        by[v].append(p); tv[v] = t
    vids = sorted(by)
    vid = metrics(np.array([tv[v] for v in vids]), np.array([np.median(by[v]) for v in vids]))
    return frame, vid, sc, clf, cols


rand_cols = np.random.default_rng(SEED).choice(D, K, replace=False)
methods = {
    f"All {D} features (baseline)": np.arange(D),
    f"QAOA, block-wise ({K} of {D})": sel_qaoa,
    f"Exact QUBO optimum ({K})": sel_exact,
    f"Greedy QUBO ({K})": sel_greedy,
    f"Top-{K} by relevance": np.argsort(-rel_all)[:K],
    f"Random {K}": rand_cols,
}
results, qaoa_model = {}, None
print(f"\n{'Method':34s}{'frame acc':>10s}{'video acc':>10s}{'video F1':>10s}{'video AUC':>10s}")
for name, cols in methods.items():
    fr, vd, sc, clf, cols_sorted = evaluate(cols)
    results[name] = {"features": int(len(cols_sorted)), "frame_level": fr, "video_level": vd}
    print(f"{name:34s}{fr['accuracy']:>10.4f}{vd['accuracy']:>10.4f}{vd['f1']:>10.4f}{vd['roc_auc']:>10.4f}")
    if name.startswith("QAOA"):
        qaoa_model = {"scaler": sc, "classifier": clf, "selected": cols_sorted.tolist(),
                      "n_total": D, "block": BLOCK, "keep_per_block": KEEP}

qname = next(n for n in results if n.startswith("QAOA"))
joblib.dump(qaoa_model, OUT / "video_qaoa_classifier.joblib")
summary = {
    "method": "Block-wise QAOA feature selection (numpy simulation) + Logistic Regression",
    "n_total": D, "n_selected": K, "blocks": n_blocks, "qubits_per_block": BLOCK,
    "keep_per_block": KEEP, "qaoa_depth": P_DEPTH, "restarts": SEEDS, "shots": SHOTS,
    "qaoa_matches_exact_blocks": matches, "mean_energy_gap": round(float(np.mean(gaps)), 5),
    "mean_feasible_shot_fraction": round(float(np.mean(feas_fracs)), 3),
    "frame_level": results[qname]["frame_level"],
    "video_level": results[qname]["video_level"],
    "comparison": results,
}
(OUT / "video_qaoa_metrics.json").write_text(json.dumps(summary, indent=2))
print("\nSaved datasets_video_out/video_qaoa_classifier.joblib and video_qaoa_metrics.json")