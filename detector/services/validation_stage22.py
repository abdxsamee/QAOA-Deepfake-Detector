"""Leakage-aware repeated validation for the Stage 2.2 supervised QUBO."""
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from .metrics import classification_metrics
from .qaoa_stage22 import run_stage22_qaoa
from .features import FEATURE_NAMES


def run_stage22_validation(X,y,groups,folds=5,shots=512,maxiter=25):
    y=np.asarray(y,int); groups=np.asarray(groups)
    if min(np.bincount(y,minlength=2)) < folds*2:
        raise ValueError(f'For {folds}-fold evaluation, aim for at least {folds*2} valid images per class; 20/class is recommended for a minimally useful run.')
    splitter=StratifiedGroupKFold(n_splits=folds,shuffle=True,random_state=2026)
    splits=list(splitter.split(X,y,groups))
    if any(len(np.unique(y[te]))<2 or len(np.unique(y[tr]))<2 for tr,te in splits):
        raise ValueError('Grouped folds do not contain both classes. Add more independent source groups per class.')
    methods=['all_12_features','exact_classical_optimum','greedy_classical','random_4_feature','qaoa_p1','qaoa_p2','qaoa_p3']
    results={m:[] for m in methods}; chosen={m:[] for m in methods if m!='all_12_features'}; diag=[]
    for fold,(tr,te) in enumerate(splits,1):
        scaler=StandardScaler().fit(X[tr]); Xtr=scaler.transform(X[tr]); Xte=scaler.transform(X[te]); ytr=y[tr]; yte=y[te]
        q=run_stage22_qaoa(Xtr,ytr,reps_values=(1,2,3),seeds=(2026+fold,),shots=shots,cardinality=4,maxiter=maxiter)
        rng=np.random.default_rng(8800+fold)
        sel={'all_12_features':list(range(12)),'exact_classical_optimum':q['exact_selected'],'greedy_classical':q['greedy_selected'],'random_4_feature':sorted(rng.choice(12,4,replace=False).tolist())}
        for d in ('1','2','3'): sel['qaoa_p'+d]=q['depth_summaries'][d]['best_run']['selected_features']
        for method,cols in sel.items():
            model=LogisticRegression(max_iter=3000,class_weight='balanced',random_state=42).fit(Xtr[:,cols],ytr)
            pred=model.predict(Xte[:,cols]); prob=model.predict_proba(Xte[:,cols])[:,1]
            results[method].append(classification_metrics(yte,pred,prob))
            if method!='all_12_features': chosen[method].append({'indices':cols,'names':[FEATURE_NAMES[i] for i in cols]})
        diag.append({'fold':fold,'exact_energy':q['exact_energy'],'depths':{d:{'best_energy':q['depth_summaries'][d]['best_run']['best_sample_energy'],'exact_reached':q['depth_summaries'][d]['optimal_sample_runs']} for d in ('1','2','3')}})
    summary={}
    for method,rows in results.items():
        summary[method]={}
        for metric in ('accuracy','precision','recall','f1','roc_auc'):
            vals=[r[metric] for r in rows if r[metric] is not None]
            summary[method][metric+'_mean']=round(float(np.mean(vals)),4) if vals else None
            summary[method][metric+'_std']=round(float(np.std(vals,ddof=1)),4) if len(vals)>1 else (0.0 if vals else None)
        summary[method]['folds']=rows
    return {'fold_count':folds,'summary':summary,'selected_features_by_fold':chosen,'diagnostics':diag,'objective':'mutual-information relevance and pairwise correlation redundancy, fitted separately inside each training fold','note':'All feature relevance, redundancy, scaling and QAOA selection use training-fold data only. Test folds are untouched. Grouped splitting uses source_group metadata; reported performance is exploratory and depends on dataset diversity.'}
