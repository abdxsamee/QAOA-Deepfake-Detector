import json
from collections import defaultdict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.preprocessing import StandardScaler

NPZ = "datasets_video_out/resnet18_finetuned_embeddings.npz"   # use the path printed at the end of training

d = np.load(NPZ, allow_pickle=True)
X, y = d["X"].astype(float), d["y"].astype(int)        # y: 1 = real, 0 = fake
split = np.array([str(s).lower() for s in d["split"]])
video = np.array([str(v) for v in d["original_paths"]])  # video id of each frame

tr, te = split == "train", split == "test"
scaler = StandardScaler().fit(X[tr])
clf = LogisticRegression(max_iter=3000, class_weight="balanced", random_state=42)
clf.fit(scaler.transform(X[tr]), y[tr])

prob_fake = clf.predict_proba(scaler.transform(X[te]))[:, list(clf.classes_).index(0)]
is_fake = (y[te] == 0).astype(int)                     # positive class = fake


def report(name, truth, p):
    pred = (p >= 0.5).astype(int)
    r = {"n": int(len(truth)),
         "accuracy": round(accuracy_score(truth, pred), 4),
         "precision": round(precision_score(truth, pred, zero_division=0), 4),
         "recall": round(recall_score(truth, pred, zero_division=0), 4),
         "f1": round(f1_score(truth, pred, zero_division=0), 4),
         "roc_auc": round(roc_auc_score(truth, p), 4),
         "confusion [[real->real, real->fake],[fake->real, fake->fake]]":
             confusion_matrix(truth, pred, labels=[0, 1]).tolist()}
    print(name, json.dumps(r, indent=2))
    return r


frame_res = report("FRAME-LEVEL (test)", is_fake, prob_fake)

# Combine frames into one score per video (median of frame fake-probabilities)
by_video, truth_v = defaultdict(list), {}
for v, p, t in zip(video[te], prob_fake, is_fake):
    by_video[v].append(p)
    truth_v[v] = t
vids = sorted(by_video)
video_res = report("VIDEO-LEVEL (test)",
                   np.array([truth_v[v] for v in vids]),
                   np.array([np.median(by_video[v]) for v in vids]))

json.dump({"frame_level": frame_res, "video_level": video_res},
          open("datasets_video_out/video_eval_metrics.json", "w"), indent=2)
import joblib
joblib.dump({"scaler": scaler, "classifier": clf}, "datasets_video_out/video_classifier.joblib")
print("Saved datasets_video_out/video_classifier.joblib")

print("Saved datasets_video_out/video_eval_metrics.json")