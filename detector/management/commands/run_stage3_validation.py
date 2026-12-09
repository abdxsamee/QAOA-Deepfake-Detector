"""Leakage-aware PCA + classical/QAOA feature selection on CNN embeddings."""
from pathlib import Path
import json
import numpy as np
from django.core.management.base import BaseCommand, CommandError
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,confusion_matrix
from detector.services.qaoa_stage22 import run_stage22_qaoa

METHODS=['cnn_pca_all12','exact_classical_optimum','greedy_classical','random_4_component','qaoa_p1','qaoa_p2','qaoa_p3']
METRICS=('accuracy','precision','recall','f1','roc_auc')
def metrics(y,p,s):
    return {'accuracy':float(accuracy_score(y,p)),'precision':float(precision_score(y,p,zero_division=0)),
      'recall':float(recall_score(y,p,zero_division=0)),'f1':float(f1_score(y,p,zero_division=0)),
      'roc_auc':float(roc_auc_score(y,s)) if len(np.unique(y))==2 else None,'confusion_matrix':confusion_matrix(y,p,labels=[0,1]).tolist(),'test_size':len(y)}
def fit_eval(A,y,B,ye,cols,seed):
    clf=LogisticRegression(max_iter=3000,class_weight='balanced',random_state=seed)
    clf.fit(A[:,cols],y); return metrics(ye,clf.predict(B[:,cols]),clf.predict_proba(B[:,cols])[:,1])
def summarize(rows):
    o={}
    for name,rs in rows.items():
        o[name]={}
        for m in METRICS:
            v=[r[m] for r in rs if r[m] is not None]
            o[name][m+'_mean']=float(np.mean(v)) if v else None
            o[name][m+'_std']=float(np.std(v,ddof=1)) if len(v)>1 else (0.0 if v else None)
        o[name]['runs']=rs
    return o
class Command(BaseCommand):
    help='Run train-only CV and one held-out validation/test evaluation using CNN embeddings.'
    def add_arguments(self,p):
        p.add_argument('--embeddings',default='datasets_stage3/resnet18_embeddings.npz')
        p.add_argument('--folds',type=int,default=5); p.add_argument('--seed',type=int,default=2026)
        p.add_argument('--shots',type=int,default=512); p.add_argument('--maxiter',type=int,default=20)
        p.add_argument('--random-subsets',type=int,default=20); p.add_argument('--evaluation-split',choices=['valid','test'],default='valid')
        p.add_argument('--pca-components',type=int,default=12)
    def handle(self,*a,**o):
        fp=Path(o['embeddings'])
        if not fp.exists(): raise CommandError(f'Embeddings not found: {fp}; run extract_stage3_embeddings first.')
        z=np.load(fp,allow_pickle=False); X=z['X'].astype('float32'); y=z['y'].astype(int); split=z['split'].astype(str)
        tr=np.where(split=='train')[0]; ev=np.where(split==o['evaluation_split'])[0]
        if not len(tr) or not len(ev): raise CommandError(f'Need train and {o["evaluation_split"]} records; found {len(tr)} and {len(ev)}.')
        if o['pca_components']!=12: raise CommandError('This QAOA comparison currently requires exactly 12 PCA components.')
        Xt,yt,Xe,ye=X[tr],y[tr],X[ev],y[ev]
        cv=StratifiedKFold(n_splits=o['folds'],shuffle=True,random_state=o['seed']); cvrows={m:[] for m in METHODS}
        for fold,(ii,jj) in enumerate(cv.split(Xt,yt),1):
            # Fit all transformations on the training fold only.
            sc=StandardScaler().fit(Xt[ii]); A=sc.transform(Xt[ii]); V=sc.transform(Xt[jj])
            pca=PCA(n_components=12,random_state=o['seed']).fit(A); A=pca.transform(A); V=pca.transform(V)
            q=run_stage22_qaoa(A,yt[ii],reps_values=(1,2,3),seeds=(o['seed']+fold,),shots=o['shots'],cardinality=4,maxiter=o['maxiter'])
            cols={'cnn_pca_all12':list(range(12)),'exact_classical_optimum':q['exact_selected'],'greedy_classical':q['greedy_selected']}
            for d in ('1','2','3'): cols['qaoa_p'+d]=q['depth_summaries'][d]['best_run']['selected_features']
            for m,c in cols.items(): cvrows[m].append(fit_eval(A,yt[ii],V,yt[jj],c,o['seed']))
            rng=np.random.default_rng(o['seed']+fold*100); rr=[fit_eval(A,yt[ii],V,yt[jj],sorted(rng.choice(12,4,replace=False)),o['seed']) for _ in range(o['random_subsets'])]
            cvrows['random_4_component'].append({m:float(np.mean([r[m] for r in rr])) for m in METRICS})
            self.stdout.write(f'Completed CNN train CV fold {fold}/{o["folds"]}')
        # Refit transforms and selection on full training only; held-out split remains untouched.
        sc=StandardScaler().fit(Xt); A=sc.transform(Xt); B=sc.transform(Xe); pca=PCA(n_components=12,random_state=o['seed']).fit(A); A=pca.transform(A); B=pca.transform(B)
        q=run_stage22_qaoa(A,yt,reps_values=(1,2,3),seeds=(o['seed'],),shots=o['shots'],cardinality=4,maxiter=o['maxiter'])
        cols={'cnn_pca_all12':list(range(12)),'exact_classical_optimum':q['exact_selected'],'greedy_classical':q['greedy_selected']}
        for d in ('1','2','3'): cols['qaoa_p'+d]=q['depth_summaries'][d]['best_run']['selected_features']
        evrows={m:[] for m in METHODS}
        for m,c in cols.items(): evrows[m].append(fit_eval(A,yt,B,ye,c,o['seed']))
        rng=np.random.default_rng(o['seed']); rr=[fit_eval(A,yt,B,ye,sorted(rng.choice(12,4,replace=False)),o['seed']) for _ in range(o['random_subsets'])]
        evrows['random_4_component']=[{m:float(np.mean([r[m] for r in rr])) for m in METRICS}]
        report={'stage':'3','model':'ImageNet-pretrained torchvision ResNet18; 512-dimensional global-average-pool embeddings',
          'embeddings_file':str(fp.resolve()),'train_count':len(tr),'evaluation_split':o['evaluation_split'],'evaluation_count':len(ev),
          'pca':{'components':12,'fit':'inside each training fold; refit on full train for held-out evaluation','explained_variance_ratio_sum':float(pca.explained_variance_ratio_.sum())},
          'cv':{'method':'StratifiedKFold on train split only; scaler and PCA fit within fold','folds':o['folds'],'seed':o['seed'],'metrics':summarize(cvrows)},
          'held_out_evaluation':{'split':o['evaluation_split'],'metrics':summarize(evrows),'selected_components':{m:c for m,c in cols.items()}},
          'qaoa':{'shots':o['shots'],'maxiter':o['maxiter'],'depths':[1,2,3]},
          'limitations':['ResNet18 is ImageNet-pretrained, not fine-tuned on a balanced multi-source authenticity dataset.','The supplied Kaggle real and fake classes originate from different source datasets (FFHQ and 1 Million Fake Faces); source/domain confounding remains.','A source-independent claim requires additional datasets containing both real and generated images and a source-held-out protocol.','QAOA is local statevector simulation; no quantum advantage is established.','Run test evaluation only once after decisions are frozen using train CV and validation.']}
        out=Path('reports'); out.mkdir(exist_ok=True); dest=out/f'stage3_{o["evaluation_split"]}_report.json'; dest.write_text(json.dumps(report,indent=2),encoding='utf-8')
        self.stdout.write(self.style.SUCCESS(f'Stage 3 report saved: {dest.resolve()}'))
        for m in METHODS:
            r=evrows[m][0]; self.stdout.write(f'{m}: accuracy={r["accuracy"]} F1={r["f1"]} AUC={r["roc_auc"]}')
