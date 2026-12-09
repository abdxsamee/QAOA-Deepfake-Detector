"""Repeated, duplicate-aware Stage 2.1 classification validation."""
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from .metrics import classification_metrics
from .qaoa import run_qaoa_experiments
from .features import FEATURE_NAMES


def run_stage21_validation(X, y, groups, folds=5, qaoa_seeds=(0,), shots=1024, maxiter=40):
    """Evaluate baselines and training-fold-only QAOA selections on common folds."""
    y = np.asarray(y, dtype=int)
    groups = np.asarray(groups)
    class_counts = np.bincount(y, minlength=2)
    if min(class_counts) < folds:
        raise ValueError(f"At least {folds} valid images per class are required for {folds}-fold validation.")
    splitter_name = "StratifiedGroupKFold (exact SHA-256 duplicates kept together)"
    try:
        splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=42)
        splits = list(splitter.split(X, y, groups))
        # Every test fold should contain both classes.
        if any(len(np.unique(y[te])) < 2 for _, te in splits):
            raise ValueError("A grouped fold lacks a class")
    except (ValueError, TypeError):
        splitter_name = "StratifiedKFold fallback (duplicate grouping unavailable)"
        splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
        splits = list(splitter.split(X, y))

    methods = ["all_12_features", "exact_classical_optimum", "greedy_classical", "random_4_feature", "qaoa_p1", "qaoa_p2", "qaoa_p3"]
    fold_results = {m: [] for m in methods}
    selected_log = {m: [] for m in methods if m != "all_12_features"}
    qaoa_diagnostics = []
    for fold_no, (train_idx, test_idx) in enumerate(splits, 1):
        Xtr_raw, Xte_raw = X[train_idx], X[test_idx]
        ytr, yte = y[train_idx], y[test_idx]
        scaler = StandardScaler().fit(Xtr_raw)
        Xtr, Xte = scaler.transform(Xtr_raw), scaler.transform(Xte_raw)
        q = run_qaoa_experiments(Xtr, ytr, reps_values=(1, 2, 3), seeds=qaoa_seeds,
                                 shots=shots, cardinality=4, maxiter=maxiter)
        rng = np.random.default_rng(4200 + fold_no)
        random_set = sorted(rng.choice(12, size=4, replace=False).tolist())
        selections = {
            "all_12_features": list(range(12)),
            "exact_classical_optimum": q["exact_classical_selected"],
            "greedy_classical": q["greedy_selected"],
            "random_4_feature": random_set,
            "qaoa_p1": q["depth_summaries"]["1"]["best_run"]["selected_features"],
            "qaoa_p2": q["depth_summaries"]["2"]["best_run"]["selected_features"],
            "qaoa_p3": q["depth_summaries"]["3"]["best_run"]["selected_features"],
        }
        for method, cols in selections.items():
            clf = LogisticRegression(max_iter=2500, class_weight="balanced", random_state=42)
            clf.fit(Xtr[:, cols], ytr)
            pred = clf.predict(Xte[:, cols])
            prob = clf.predict_proba(Xte[:, cols])[:, 1]
            fold_results[method].append(classification_metrics(yte, pred, prob))
            if method != "all_12_features":
                selected_log[method].append({"indices": cols, "names": [FEATURE_NAMES[i] for i in cols]})
        qaoa_diagnostics.append({"fold": fold_no, "exact_energy": q["exact_classical_optimum_energy"],
            "qaoa_best_energy": {d: q["depth_summaries"][d]["best_run"]["best_sample_energy"] for d in ("1", "2", "3")}})

    summary = {}
    for method, rows in fold_results.items():
        summary[method] = {}
        for metric in ("accuracy", "precision", "recall", "f1", "roc_auc"):
            vals = [r[metric] for r in rows if r[metric] is not None]
            summary[method][metric + "_mean"] = round(float(np.mean(vals)), 4) if vals else None
            summary[method][metric + "_std"] = round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else (0.0 if vals else None)
        summary[method]["folds"] = rows
    return {"fold_count": folds, "splitter": splitter_name, "summary": summary,
            "selected_features_by_fold": selected_log, "qaoa_diagnostics": qaoa_diagnostics,
            "qaoa_seeds_per_depth": list(qaoa_seeds), "shots_per_qaoa_run": shots,
            "optimizer_maxiter": maxiter,
            "note": "QAOA feature selection is rerun using training data only within each fold. Classification metrics are measured on each untouched test fold."}
