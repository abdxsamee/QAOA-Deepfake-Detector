"""Repeated, duplicate-grouped Stage 2.3 validation on datasets_stage23."""
from pathlib import Path
import hashlib, json
import numpy as np
from django.core.management.base import BaseCommand, CommandError
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from detector.services.dataset import inspect_dataset
from detector.services.features import extract_features, FEATURE_NAMES
from detector.services.qaoa_stage22 import run_stage22_qaoa
from detector.services.metrics import classification_metrics

class Command(BaseCommand):
    help = "Run repeated grouped CV with classical and QAOA feature-selection baselines."
    def add_arguments(self, parser):
        parser.add_argument("--dataset", default="datasets_stage23")
        parser.add_argument("--folds", type=int, default=5)
        parser.add_argument("--repeats", type=int, default=2)
        parser.add_argument("--seed", type=int, default=2026)
        parser.add_argument("--shots", type=int, default=512)
        parser.add_argument("--maxiter", type=int, default=20)
        parser.add_argument("--random-subsets", type=int, default=20)
    def handle(self, *args, **o):
        root = (Path.cwd()/o["dataset"]).resolve()
        inv = inspect_dataset(root)
        if min(inv["counts"].values()) < o["folds"] * 2:
            raise CommandError(f"Need at least {o['folds']*2} valid images per class; found {inv['counts']}.")
        X, y, paths, groups = [], [], [], []
        for item in inv["records"]:
            try:
                X.append(extract_features(item["path"]))
                y.append(item["label"]); paths.append(str(item["path"]))
                groups.append(item["sha256"])
            except Exception as exc:
                self.stderr.write(f"Skipping {item['relative_path']}: {exc}")
        X=np.asarray(X,float); y=np.asarray(y,int); groups=np.asarray(groups)
        if X.shape[1] != 12 or len(np.unique(y)) != 2:
            raise CommandError("Feature extraction did not produce a valid two-class 12-feature dataset.")
        digest_labels={}
        for item in inv["records"]:
            digest_labels.setdefault(item["sha256"], set()).add(item["label"])
        if any(len(labels)>1 for labels in digest_labels.values()):
            raise CommandError("Identical images occur in both class folders. Correct labels/remove duplicates before validation.")
        methods=["all_12_features","exact_classical_optimum","greedy_classical","random_4_feature","qaoa_p1","qaoa_p2","qaoa_p3"]
        scores={m:[] for m in methods}; selections={m:[] for m in methods if m!="all_12_features"}
        diagnostics=[]; fold_counter=0
        for repeat in range(o["repeats"]):
            splitter=StratifiedGroupKFold(n_splits=o["folds"],shuffle=True,random_state=o["seed"]+repeat)
            splits=list(splitter.split(X,y,groups))
            for fold,(tr,te) in enumerate(splits,1):
                fold_counter+=1
                if len(np.unique(y[tr]))<2 or len(np.unique(y[te]))<2:
                    raise CommandError(f"Repeat {repeat+1}, fold {fold} lacks both classes; reduce folds or add independent groups.")
                scaler=StandardScaler().fit(X[tr]); Xtr=scaler.transform(X[tr]); Xte=scaler.transform(X[te])
                q=run_stage22_qaoa(Xtr,y[tr],reps_values=(1,2,3),seeds=(o["seed"]+repeat*100+fold,),shots=o["shots"],cardinality=4,maxiter=o["maxiter"])
                rng=np.random.default_rng(o["seed"]+repeat*1000+fold)
                random_scores=[]
                selections_this={}
                selections_this["all_12_features"]=list(range(12))
                selections_this["exact_classical_optimum"]=q["exact_selected"]
                selections_this["greedy_classical"]=q["greedy_selected"]
                for d in ("1","2","3"):
                    selections_this["qaoa_p"+d]=q["depth_summaries"][d]["best_run"]["selected_features"]
                for name,cols in selections_this.items():
                    clf=LogisticRegression(max_iter=3000,class_weight="balanced",random_state=o["seed"]).fit(Xtr[:,cols],y[tr])
                    pred=clf.predict(Xte[:,cols]); prob=clf.predict_proba(Xte[:,cols])[:,1]
                    scores[name].append(classification_metrics(y[te],pred,prob))
                    if name!="all_12_features": selections[name].append({"repeat":repeat+1,"fold":fold,"indices":cols,"names":[FEATURE_NAMES[i] for i in cols]})
                for r in range(o["random_subsets"]):
                    cols=sorted(rng.choice(12,4,replace=False).tolist())
                    clf=LogisticRegression(max_iter=3000,class_weight="balanced",random_state=o["seed"]).fit(Xtr[:,cols],y[tr])
                    pred=clf.predict(Xte[:,cols]); prob=clf.predict_proba(Xte[:,cols])[:,1]
                    random_scores.append(classification_metrics(y[te],pred,prob))
                # Store the mean over random subsets as this fold's single result.
                scores["random_4_feature"].append({
                    metric: (float(np.mean([r[metric] for r in random_scores if r[metric] is not None])) if any(r[metric] is not None for r in random_scores) else None)
                    for metric in ("accuracy","precision","recall","f1","roc_auc")
                })
                diagnostics.append({"repeat":repeat+1,"fold":fold,"train_n":len(tr),"test_n":len(te),
                    "exact_energy":q["exact_energy"],"depths":{d:{
                    "best_sample_energy":q["depth_summaries"][d]["best_run"]["best_sample_energy"],
                    "exact_optimum_runs":q["depth_summaries"][d]["optimal_sample_runs"]} for d in ("1","2","3")}})
                self.stdout.write(f"Completed repeat {repeat+1}/{o['repeats']} fold {fold}/{o['folds']}")
        summary={}
        for method,rows in scores.items():
            summary[method]={}
            for metric in ("accuracy","precision","recall","f1","roc_auc"):
                vals=[r[metric] for r in rows if r[metric] is not None]
                summary[method][metric+"_mean"]=round(float(np.mean(vals)),4) if vals else None
                summary[method][metric+"_std"]=round(float(np.std(vals,ddof=1)),4) if len(vals)>1 else (0.0 if vals else None)
            summary[method]["fold_results"]=rows
        report={"stage":"2.3","dataset":str(root),"dataset_fingerprint":inv["fingerprint"],
            "counts":inv["counts"],"valid_images":len(y),"repeats":o["repeats"],"folds":o["folds"],
            "total_evaluation_folds":fold_counter,"random_seed":o["seed"],"shots":o["shots"],
            "optimizer_maxiter":o["maxiter"],"random_subsets_per_fold":o["random_subsets"],
            "splitter":"Repeated StratifiedGroupKFold; exact SHA-256 duplicates kept in one group",
            "methods":summary,"selected_features_by_fold":selections,"qaoa_diagnostics":diagnostics,
            "limitations":["Near-duplicate/perceptual grouping is not applied automatically; inspect the dataset audit.",
            "Repeated folds overlap across repeats and are not independent observations.",
            "Handcrafted descriptors and local statevector simulation do not establish quantum advantage."]}
        report_dir=Path.cwd()/"reports"; report_dir.mkdir(exist_ok=True)
        report_path=report_dir/"stage23_validation.json"
        report_path.write_text(json.dumps(report,indent=2),encoding="utf-8")
        self.stdout.write(self.style.SUCCESS(f"Stage 2.3 report saved: {report_path}"))
        for method in methods:
            self.stdout.write(f"{method}: accuracy={summary[method]['accuracy_mean']} F1={summary[method]['f1_mean']} AUC={summary[method]['roc_auc_mean']}")
