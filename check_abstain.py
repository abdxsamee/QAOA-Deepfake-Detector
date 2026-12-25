import joblib
import numpy as np
from collections import defaultdict

d = np.load("datasets_video_out/resnet18_finetuned_embeddings.npz", allow_pickle=True)
b = joblib.load("datasets_video_out/video_qaoa_classifier.joblib")
X, y = d["X"].astype(float), d["y"].astype(int)
split = np.array([str(s).lower() for s in d["split"]])
vid = np.array([str(v) for v in d["original_paths"]])
cols, sc, clf = np.array(b["selected"]), b["scaler"], b["classifier"]
p = clf.predict_proba(sc.transform(X[:, cols]))[:, list(clf.classes_).index(0)]

for name in ("valid", "test"):
    m = split == name
    by, truth = defaultdict(list), {}
    for v, pf, t in zip(vid[m], p[m], (y[m] == 0)):
        by[v].append(pf); truth[v] = bool(t)
    share = {v: float(np.mean(np.array(a) > 0.5)) for v, a in by.items()}
    print(f"\n{name}: {len(share)} videos")
    print(f"{'real<=':>7s}{'fake>=':>8s}{'uncertain':>11s}{'wrong':>7s}{'acc on decided':>16s}")
    for lo, hi in [(0.5, 0.5), (0.3, 0.7), (0.2, 0.8), (0.1, 0.9)]:
        dec = wrong = 0
        for v, s in share.items():
            if lo < s < hi: continue
            dec += 1
            wrong += (s >= hi) != truth[v]
        print(f"{lo:>7.1f}{hi:>8.1f}{len(share)-dec:>11d}{wrong:>7d}{(1-wrong/max(dec,1)):>16.1%}")