"""Supervised relevance + redundancy QUBO for Stage 2.2."""
import numpy as np
from sklearn.feature_selection import mutual_info_classif
from .qaoa import _one_qaoa_run, _enumerate_exact, _greedy_selection
from .features import FEATURE_NAMES


def build_supervised_qubo(X, y, cardinality=4, cardinality_penalty=3.0, redundancy_penalty=0.35):
    X=np.asarray(X,float); y=np.asarray(y,int); n=X.shape[1]
    relevance=mutual_info_classif(X,y,random_state=42,discrete_features=False)
    relevance=np.nan_to_num(relevance,nan=0.0,posinf=0.0,neginf=0.0)
    if relevance.max()>0: relevance=relevance/relevance.max()
    corr=np.nan_to_num(np.abs(np.corrcoef(X,rowvar=False)),nan=0.0,posinf=0.0,neginf=0.0)
    k=min(cardinality,n); lam=float(cardinality_penalty)
    linear={i:-float(relevance[i])+lam*(1-2*k) for i in range(n)}
    quadratic={(i,j):2*lam+redundancy_penalty*float(corr[i,j]) for i in range(n) for j in range(i+1,n)}
    return linear,quadratic,relevance.tolist(),corr.tolist()


def run_stage22_qaoa(X,y,reps_values=(1,2,3),seeds=(0,),shots=1024,cardinality=4,maxiter=35):
    linear,quadratic,relevance,corr=build_supervised_qubo(X,y,cardinality)
    exact_energy,exact_selected,_=_enumerate_exact(X.shape[1],linear,quadratic)
    summaries={}; diagnostics={}
    for depth in reps_values:
        runs=[_one_qaoa_run(linear,quadratic,depth,shots,int(seed),cardinality,maxiter=maxiter) for seed in seeds]
        best=min(runs,key=lambda r:r['best_sample_energy'])
        summaries[str(depth)]={'best_run':best,'mean_energy':float(np.mean([r['energy'] for r in runs])),'mean_best_sample_energy':float(np.mean([r['best_sample_energy'] for r in runs])),'optimal_sample_runs':sum(abs(r['best_sample_energy']-exact_energy)<1e-8 for r in runs),'runs':runs}
    return {'objective':'training-fold mutual-information relevance minus pairwise absolute-correlation redundancy with exact-cardinality penalty','relevance':relevance,'correlation':corr,'exact_energy':exact_energy,'exact_selected':exact_selected,'exact_selected_names':[FEATURE_NAMES[i] for i in exact_selected],'greedy_selected':_greedy_selection(X.shape[1],linear,quadratic,cardinality),'depth_summaries':summaries,'shots':shots,'maxiter':maxiter}
