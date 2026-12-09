from sklearn.feature_selection import mutual_info_classif
import csv
from pathlib import Path
import joblib
import numpy as np
from PIL import Image, UnidentifiedImageError
from django.conf import settings
from django.core.files.storage import FileSystemStorage
from django.http import HttpResponse
from django.shortcuts import render, get_object_or_404
from django.views.decorators.http import require_POST
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from .models import Experiment
from .services.features import extract_features, FEATURE_NAMES
from .services.features_stage1 import extract_features as extract_features_stage1, FEATURE_NAMES as FEATURE_NAMES_STAGE1
from .services.qaoa import run_qaoa_experiments
from .services.qaoa_stage1 import run_qaoa as run_qaoa_stage1
from .services.dataset import inspect_dataset, IMAGE_EXTENSIONS
from .services.metrics import classification_metrics
from .services.validation import run_stage21_validation
from .services.dataset_stage22 import audit_dataset
from .services.validation_stage22 import run_stage22_validation

DATA_DIR = settings.BASE_DIR / "datasets"
MODEL_PATH = settings.BASE_DIR / "trained_model_stage2.joblib"
MODEL_PATH_STAGE1 = settings.BASE_DIR / "trained_model_stage1.joblib"
SEED = 42
NORMAL_MODEL_PATH = settings.BASE_DIR / "trained_model_normal.joblib"

def collect_dataset(inventory=None, stage=2):
    inventory = inventory or inspect_dataset(DATA_DIR)
    extractor = extract_features if stage == 2 else extract_features_stage1
    X, y, paths = [], [], []
    for item in inventory["records"]:
        try:
            X.append(extractor(item["path"])); y.append(item["label"]); paths.append(item["path"])
        except Exception:
            continue
    return np.asarray(X, dtype=float), np.asarray(y, dtype=int), paths

def _dashboard_context():
    inventory = inspect_dataset(DATA_DIR)
    return {"counts": inventory["counts"], "inventory": inventory,
            "experiments": Experiment.objects.all()[:15],
            "minimum_met": min(inventory["counts"].values()) >= 5,
            "feature_names": FEATURE_NAMES}

def index(request):
    return render(request, "detector/index.html")

def incerest_dashboard(request):
    return render(request, "detector/home.html", _dashboard_context())

def normal_dashboard(request):
    return render(request, "detector/normal.html", _dashboard_context())

def _split_and_scale(X, y):
    indices = np.arange(len(y))
    train_idx, test_idx = train_test_split(indices, test_size=0.25, random_state=SEED, stratify=y)
    scaler = StandardScaler()
    return train_idx, test_idx, scaler.fit_transform(X[train_idx]), scaler.transform(X[test_idx]), y[train_idx], y[test_idx], scaler

def _fit_metrics(Xtr, Xte, ytr, yte, selected):
    selected = list(selected)
    clf = LogisticRegression(max_iter=2500, class_weight="balanced", random_state=SEED)
    clf.fit(Xtr[:, selected], ytr)
    pred = clf.predict(Xte[:, selected]); prob = clf.predict_proba(Xte[:, selected])[:, 1]
    return classification_metrics(yte, pred, prob), clf

@require_POST
def train_model(request):
    """Stage 2: 12 features; QAOA p=1,2,3; ten seeds per depth."""
    inventory = inspect_dataset(DATA_DIR)
    X, y, _ = collect_dataset(inventory, stage=2)
    counts = inventory["counts"]
    if len(X) < 10 or len(np.unique(y)) < 2 or min(np.bincount(y, minlength=2)) < 5:
        ctx = _dashboard_context(); ctx["error"] = "Training needs at least 5 valid images in each class."
        return render(request, "detector/index.html", ctx)
    if X.shape[1] != 12:
        ctx = _dashboard_context(); ctx["error"] = f"Stage 2 expects 12 features; extracted {X.shape[1]}."
        return render(request, "detector/index.html", ctx)
    try:
        train_idx, test_idx, Xtr, Xte, ytr, yte, scaler = _split_and_scale(X, y)
        qaoa = run_qaoa_experiments(Xtr, ytr, reps_values=(1, 2, 3), seeds=range(10), shots=2048, cardinality=4, maxiter=60)
        # Common baselines, all evaluated on the same untouched holdout set.
        all_metrics, _ = _fit_metrics(Xtr, Xte, ytr, yte, range(12))
        exact_metrics, _ = _fit_metrics(Xtr, Xte, ytr, yte, qaoa["exact_classical_selected"])
        greedy_metrics, _ = _fit_metrics(Xtr, Xte, ytr, yte, qaoa["greedy_selected"])
        rng = np.random.default_rng(SEED)
        random_selected = sorted(rng.choice(12, size=4, replace=False).tolist())
        random_metrics, _ = _fit_metrics(Xtr, Xte, ytr, yte, random_selected)
        depth_metrics = {}
        best_overall = None
        for depth, summary in qaoa["depth_summaries"].items():
            selected = summary["best_run"]["selected_features"]
            if not selected:
                selected = qaoa["exact_classical_selected"]
            metrics, clf = _fit_metrics(Xtr, Xte, ytr, yte, selected)
            depth_metrics[depth] = {"metrics": metrics, "selected_features": selected,
                                    "selected_names": [FEATURE_NAMES[i] for i in selected],
                                    "best_sample_energy": summary["best_run"]["best_sample_energy"]}
            if best_overall is None or summary["best_run"]["best_sample_energy"] < best_overall[0]:
                best_overall = (summary["best_run"]["best_sample_energy"], selected, clf, depth)
        _, selected, chosen_clf, chosen_depth = best_overall
        bundle = {"scaler": scaler, "classifier": chosen_clf, "selected": selected,
                  "feature_names": FEATURE_NAMES, "dataset_fingerprint": inventory["fingerprint"],
                  "random_seed": SEED, "experiment_method": f"QAOA p={chosen_depth} best sampled energy"}
        joblib.dump(bundle, MODEL_PATH)
        metrics = {"all_12_features": all_metrics, "exact_classical_optimum": exact_metrics,
                   "greedy_classical": greedy_metrics, "random_4_feature": random_metrics,
                   "qaoa_by_depth": depth_metrics}
        config = {"stage": 2, "features": FEATURE_NAMES, "feature_count": 12,
                  "qaoa_depths": [1, 2, 3], "random_seeds": list(range(10)),
                  "shots_per_run": 2048, "optimizer_maxiter": 80, "selected_cardinality": 4,
                  "split": "stratified random 75/25", "split_seed": SEED,
                  "same_holdout_for_all_methods": True, "random_feature_indices": random_selected}
        exp = Experiment.objects.create(name="Stage 2: 12-feature QAOA p=1/2/3, 10 seeds",
            dataset_fingerprint=inventory["fingerprint"], dataset_real_count=counts["real"],
            dataset_fake_count=counts["fake"], train_count=len(train_idx), test_count=len(test_idx),
            random_seed=SEED, metrics=metrics, qaoa_result=qaoa, configuration=config,
            model_file=MODEL_PATH.name)
        ctx = _dashboard_context(); ctx.update({"trained": True, "stage2": True, "metrics": metrics,
            "qaoa": qaoa, "experiment": exp, "selected_names": [FEATURE_NAMES[i] for i in selected],
            "chosen_depth": chosen_depth,
            "qaoa_feature_frequency": {name: {depth: summary["feature_selection_frequency"][name] for depth, summary in qaoa["depth_summaries"].items()} for name in FEATURE_NAMES}})
        return render(request, "detector/index.html", ctx)
    except Exception as exc:
        ctx = _dashboard_context(); ctx["error"] = f"Stage 2 training failed: {type(exc).__name__}: {exc}"
        return render(request, "detector/index.html", ctx)


@require_POST
def validate_stage21(request):
    """Repeated stratified validation; QAOA is rerun inside each training fold."""
    inventory = inspect_dataset(DATA_DIR)
    X, y, paths = collect_dataset(inventory, stage=2)
    if X.ndim != 2 or X.shape[1] != 12 or len(np.unique(y)) < 2:
        ctx = _dashboard_context(); ctx["error"] = "Stage 2.1 requires a valid 12-feature dataset with both classes."
        return render(request, "detector/index.html", ctx)
    if min(np.bincount(y, minlength=2)) < 5:
        ctx = _dashboard_context(); ctx["error"] = "Stage 2.1 requires at least 5 valid images per class for 5-fold validation."
        return render(request, "detector/index.html", ctx)
    # Keep exact duplicate images in the same fold to reduce train/test leakage.
    digest_by_path = {str(r["path"]): r["sha256"] for r in inventory["records"]}
    groups = [digest_by_path.get(str(p), str(p)) for p in paths]
    try:
        result = run_stage21_validation(X, y, groups, folds=5, qaoa_seeds=(0,), shots=1024, maxiter=40)
        exp = Experiment.objects.create(
            name="Stage 2.1: duplicate-aware 5-fold classification validation",
            dataset_fingerprint=inventory["fingerprint"],
            dataset_real_count=inventory["counts"]["real"], dataset_fake_count=inventory["counts"]["fake"],
            train_count=int(round(len(y) * 0.8)), test_count=int(round(len(y) * 0.2)), random_seed=42,
            metrics=result["summary"], qaoa_result={"diagnostics": result["qaoa_diagnostics"],
                "selected_features_by_fold": result["selected_features_by_fold"]},
            configuration={"stage": "2.1", "folds": 5, "splitter": result["splitter"],
                "qaoa_seeds_per_depth": result["qaoa_seeds_per_depth"], "shots": result["shots_per_qaoa_run"],
                "optimizer_maxiter": result["optimizer_maxiter"], "feature_count": 12,
                "selection_rerun_inside_each_training_fold": True}, model_file="")
        ctx = _dashboard_context(); ctx.update({"stage21": result, "stage21_experiment": exp})
        return render(request, "detector/index.html", ctx)
    except Exception as exc:
        ctx = _dashboard_context(); ctx["error"] = f"Stage 2.1 validation failed: {type(exc).__name__}: {exc}"
        return render(request, "detector/index.html", ctx)


@require_POST
def validate_stage22(request):
    """Stage 2.2: mixed-source audit and supervised relevance/redundancy QAOA validation."""
    audit = audit_dataset(DATA_DIR)
    X, y, paths = collect_dataset(stage=2)
    if X.shape[1] != 12 or len(np.unique(y)) < 2:
        ctx = _dashboard_context(); ctx.update({"stage22_audit": audit, "error": "Stage 2.2 needs valid images in both datasets/real and datasets/fake."})
        return render(request, "detector/index.html", ctx)
    if audit["cross_class_exact_duplicates"]:
        ctx = _dashboard_context(); ctx.update({"stage22_audit": audit, "error": "Stage 2.2 is blocked because identical SHA-256 images occur under both real and fake labels. Correct the labels or remove the duplicate copies before validation."})
        return render(request, "detector/index.html", ctx)
    counts = np.bincount(y, minlength=2)
    if min(counts) < 10:
        ctx = _dashboard_context(); ctx.update({"stage22_audit": audit, "error": "Stage 2.2 validation is disabled: collect at least 10 valid images per class (20/class is recommended). Current counts: %d real, %d AI. Dataset audit is available below." % (counts[0], counts[1])})
        return render(request, "detector/index.html", ctx)
    # Source groups are read from the provenance manifest. Untracked user images are
    # grouped by exact digest so exact duplicates cannot cross folds.
    meta = {}
    manifest = DATA_DIR / "dataset_sources.csv"
    if manifest.exists():
        with manifest.open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f): meta[row.get("stored_path", "")] = row
    digest = {r["relative_path"]: r["sha256"] for r in audit["records"]}
    # Union records sharing either a source-group identifier or an exact digest.
    # This prevents both related-source leakage and exact-copy leakage.
    parent = list(range(len(paths)))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb: parent[rb] = ra
    seen_keys = {}
    for i, path in enumerate(paths):
        try: rel = str(Path(path).relative_to(DATA_DIR)).replace("\\", "/")
        except ValueError: rel = str(path)
        info = meta.get(rel, {})
        keys = ["digest:" + digest.get(rel, rel)]
        if info.get("source_group"): keys.append("source:" + info["source_group"])
        for key in keys:
            if key in seen_keys: union(i, seen_keys[key])
            else: seen_keys[key] = i
    path_index = {}
    for i, path in enumerate(paths):
        try: rel = str(Path(path).relative_to(DATA_DIR)).replace("\\", "/")
        except ValueError: rel = str(path)
        path_index[rel] = i
    for pair in audit["near_duplicates"]:
        if pair["a"] in path_index and pair["b"] in path_index:
            union(path_index[pair["a"]], path_index[pair["b"]])
    groups = [find(i) for i in range(len(paths))]
    try:
        result = run_stage22_validation(X, y, groups, folds=5, shots=512, maxiter=25)
        exp = Experiment.objects.create(name="Stage 2.2: mixed-source supervised QUBO validation",
            dataset_fingerprint=audit["fingerprint"], dataset_real_count=audit["counts"]["real"], dataset_fake_count=audit["counts"]["fake"],
            train_count=int(round(len(y)*0.8)), test_count=int(round(len(y)*0.2)), random_seed=2026,
            metrics=result["summary"], qaoa_result={"diagnostics": result["diagnostics"], "selected_features_by_fold": result["selected_features_by_fold"]},
            configuration={"stage":"2.2", "folds":5, "objective":result["objective"], "shots_per_qaoa_run":512, "optimizer_maxiter":25,
                "selection_inside_training_fold":True, "provenance_manifest":"datasets/dataset_sources.csv", "grouped_by_source":True}, model_file="")
        ctx = _dashboard_context(); ctx.update({"stage22":result,"stage22_experiment":exp,"stage22_audit":audit})
        return render(request,"detector/index.html",ctx)
    except Exception as exc:
        ctx = _dashboard_context(); ctx.update({"stage22_audit":audit,"error":f"Stage 2.2 validation failed: {type(exc).__name__}: {exc}"})
        return render(request,"detector/index.html",ctx)

@require_POST
def train_stage1(request):
    """Retained Stage 1 six-feature benchmark; writes a separate model file."""
    inventory = inspect_dataset(DATA_DIR); X, y, _ = collect_dataset(inventory, stage=1)
    if len(X) < 10 or len(np.unique(y)) < 2 or min(np.bincount(y, minlength=2)) < 5:
        ctx = _dashboard_context(); ctx["error"] = "Stage 1 requires at least five valid images per class."
        return render(request, "detector/index.html", ctx)
    try:
        train_idx, test_idx, Xtr, Xte, ytr, yte, scaler = _split_and_scale(X, y)
        q = run_qaoa_stage1(Xtr, ytr, backend_mode="simulator", reps=1, shots=2048)
        selected = q["selected_features"] or list(range(6))
        metrics, clf = _fit_metrics(Xtr, Xte, ytr, yte, selected)
        joblib.dump({"scaler": scaler, "classifier": clf, "selected": selected,
                     "feature_names": FEATURE_NAMES_STAGE1, "dataset_fingerprint": inventory["fingerprint"]}, MODEL_PATH_STAGE1)
        exp = Experiment.objects.create(name="Stage 1 preserved six-feature QAOA p=1", dataset_fingerprint=inventory["fingerprint"],
            dataset_real_count=inventory["counts"]["real"], dataset_fake_count=inventory["counts"]["fake"],
            train_count=len(train_idx), test_count=len(test_idx), random_seed=SEED,
            metrics={"stage1_qaoa": metrics}, qaoa_result=q, configuration={"stage": 1, "features": FEATURE_NAMES_STAGE1},
            model_file=MODEL_PATH_STAGE1.name)
        ctx = _dashboard_context(); ctx.update({"stage1_done": True, "stage1_metrics": metrics,
            "stage1_qaoa": q, "stage1_experiment": exp})
        return render(request, "detector/index.html", ctx)
    except Exception as exc:
        ctx = _dashboard_context(); ctx["error"] = f"Stage 1 run failed: {type(exc).__name__}: {exc}"
        return render(request, "detector/index.html", ctx)

def _analyze_uploads(request, model_path, template, missing_msg):
    def fail(msg):
        ctx = _dashboard_context(); ctx["error"] = msg
        return render(request, template, ctx)

    if not model_path.exists():
        return fail(missing_msg)
    uploads = [request.FILES.get("image1"), request.FILES.get("image2")]
    if any(not f for f in uploads):
        return fail("Select both images.")
    fs = FileSystemStorage(location=settings.MEDIA_ROOT / "uploads", base_url=settings.MEDIA_URL + "uploads/")
    model = joblib.load(model_path); output = []
    for uploaded in uploads:
        if Path(uploaded.name).suffix.lower() not in IMAGE_EXTENSIONS:
            return fail("Use JPG, PNG, WEBP, BMP or TIFF images.")
        try:
            uploaded.seek(0)
            with Image.open(uploaded) as im: im.verify()
            uploaded.seek(0)
            filename = fs.save(fs.get_available_name(Path(uploaded.name).name), uploaded)
            vector = extract_features(fs.path(filename)).reshape(1, -1)
            scaled = model["scaler"].transform(vector)
            probs = model["classifier"].predict_proba(scaled[:, model["selected"]])[0]
            fake_p = float(probs[1])
            label = "UNCERTAIN" if 0.40 <= fake_p <= 0.60 else ("AI-GENERATED" if fake_p > 0.60 else "REAL")
            output.append({"name": uploaded.name, "url": fs.url(filename), "label": label,
                           "fake_probability": round(fake_p * 100, 1),
                           "real_probability": round((1 - fake_p) * 100, 1)})
        except (OSError, UnidentifiedImageError, ValueError) as exc:
            return fail(f"Invalid image {uploaded.name}: {exc}")
    ctx = _dashboard_context(); ctx["analysis"] = output
    return render(request, template, ctx)


@require_POST
def analyze_pair(request):          # InceRestV1 (QAOA)
    return _analyze_uploads(request, MODEL_PATH, "detector/index.html",
                            "Run the Stage 2 experiment first to create the 12-feature model.")

@require_POST
def analyze_normal(request):        # Normal (classical)
    return _analyze_uploads(request, NORMAL_MODEL_PATH, "detector/normal.html",
                            "Run classical training first to create the model.")

def download_manifest(request):
    inventory = inspect_dataset(DATA_DIR); response = HttpResponse(content_type="text/csv")
    response["Content-Disposition"] = 'attachment; filename="dataset_manifest.csv"'
    source_map = {}
    source_file = DATA_DIR / "dataset_sources.csv"
    if source_file.exists():
        with source_file.open("r", encoding="utf-8-sig", newline="") as f:
            source_map = {r.get("stored_path", ""): r for r in csv.DictReader(f)}
    writer = csv.writer(response); writer.writerow(["relative_path", "label", "sha256", "width", "height", "format", "duplicate_of", "source_name", "source_url", "generator", "source_group"])
    for item in inventory["records"]:
        meta = source_map.get(item["relative_path"], {})
        writer.writerow([item["relative_path"], item["label_name"], item["sha256"], item["width"], item["height"], item["format"], item["duplicate_of"] or "", meta.get("source_name", "user_supplied_or_untracked"), meta.get("source_url", ""), meta.get("generator", ""), meta.get("source_group", "")])
    return response

def experiment_detail(request, experiment_id):
    exp = get_object_or_404(Experiment, pk=experiment_id)
    return render(request, "detector/experiment.html", {"experiment": exp})

@require_POST
def train_normal(request):
    """Normal pipeline: 12 features + Logistic Regression, no QAOA."""
    inventory = inspect_dataset(DATA_DIR)
    X, y, _ = collect_dataset(inventory, stage=2)
    counts = inventory["counts"]

    def fail(msg):
        ctx = _dashboard_context(); ctx["error"] = msg
        return render(request, "detector/normal.html", ctx)

    if len(X) < 10 or len(np.unique(y)) < 2 or min(np.bincount(y, minlength=2)) < 5:
        return fail("Training needs at least 5 valid images in each class.")
    if X.shape[1] != 12:
        return fail(f"Expected 12 features; extracted {X.shape[1]}.")
    try:
        train_idx, test_idx, Xtr, Xte, ytr, yte, scaler = _split_and_scale(X, y)

        all_metrics, all_clf = _fit_metrics(Xtr, Xte, ytr, yte, range(12))

        scores = mutual_info_classif(Xtr, ytr, random_state=SEED)
        mi_selected = sorted(np.argsort(scores)[::-1][:4].tolist())
        mi_metrics, _ = _fit_metrics(Xtr, Xte, ytr, yte, mi_selected)

        rng = np.random.default_rng(SEED)
        random_selected = sorted(rng.choice(12, size=4, replace=False).tolist())
        random_metrics, _ = _fit_metrics(Xtr, Xte, ytr, yte, random_selected)

        joblib.dump({"scaler": scaler, "classifier": all_clf, "selected": list(range(12)),
                     "feature_names": FEATURE_NAMES, "dataset_fingerprint": inventory["fingerprint"],
                     "random_seed": SEED, "experiment_method": "Classical: all 12 features"},
                    NORMAL_MODEL_PATH)

        metrics = {"all_12_features": all_metrics, "mutual_info_top4": mi_metrics,
                   "random_4_feature": random_metrics}
        exp = Experiment.objects.create(
            name="Normal: classical 12-feature Logistic Regression (no QAOA)",
            dataset_fingerprint=inventory["fingerprint"],
            dataset_real_count=counts["real"], dataset_fake_count=counts["fake"],
            train_count=len(train_idx), test_count=len(test_idx), random_seed=SEED,
            metrics=metrics, qaoa_result={},
            configuration={"stage": "normal", "features": FEATURE_NAMES, "quantum": False,
                           "split": "stratified random 75/25", "split_seed": SEED,
                           "mutual_info_indices": mi_selected,
                           "random_feature_indices": random_selected},
            model_file=NORMAL_MODEL_PATH.name)
        ctx = _dashboard_context()
        ctx.update({"trained": True, "metrics": metrics, "experiment": exp,
                    "mi_names": [FEATURE_NAMES[i] for i in mi_selected]})
        return render(request, "detector/normal.html", ctx)
    except Exception as exc:
        return fail(f"Classical training failed: {type(exc).__name__}: {exc}")
