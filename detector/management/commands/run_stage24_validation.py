"""Train-only CV and held-out validation/test evaluation for the predefined Kaggle splits."""
from pathlib import Path
import json
import numpy as np
from django.core.management.base import BaseCommand, CommandError
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from detector.services.qaoa_stage22 import run_stage22_qaoa
from detector.services.features import FEATURE_NAMES
from detector.services.metrics import classification_metrics

METHODS=['all_12_features','exact_classical_optimum','greedy_classical','random_4_feature','qaoa_p1','qaoa_p2','qaoa_p3']
METRICS=('accuracy','precision','recall','f1','roc_auc')
def score(Xtr,ytr,Xev,yev,cols,seed):
    clf=LogisticRegression(max_iter=3000,class_weight='balanced',random_state=seed)
    clf.fit(Xtr[:,cols],ytr)
    return classification_metrics(yev,clf.predict(Xev[:,cols]),clf.predict_proba(Xev[:,cols])[:,1])
def summarize(rows):
    out={}
    for method,vals in rows.items():
        out[method]={}
        for m in METRICS:
            a=[x[m] for x in vals if x.get(m) is not None]
            out[method][m+'_mean']=float(np.mean(a)) if a else None
            out[method][m+'_std']=float(np.std(a,ddof=1)) if len(a)>1 else (0.0 if a else None)
            out[method][m+'_fold_or_subset_results']=vals
    return out
class Command(BaseCommand):
    help='Run 5-fold CV on train only, then evaluate selected methods on validation (or test after model freeze).'
    def add_arguments(self,p):
        p.add_argument('--features',default='datasets_stage24/features.npz')
        p.add_argument('--folds',type=int,default=5); p.add_argument('--seed',type=int,default=2026)
        p.add_argument('--shots',type=int,default=512); p.add_argument('--maxiter',type=int,default=20)
        p.add_argument('--random-subsets',type=int,default=20)
        p.add_argument('--evaluation-split',choices=['valid','test'],default='valid')
    def handle(self,*a,**o):
        fp=Path(o['features'])
        if not fp.exists(): raise CommandError(f'Feature cache not found: {fp}. Run extract_stage24_features first.')
        z=np.load(fp,allow_pickle=False); X=z['X'].astype(float); y=z['y'].astype(int); split=z['split'].astype(str)
        train=np.where(split=='train')[0]; ev=np.where(split==o['evaluation_split'])[0]
        if not len(train) or not len(ev): raise CommandError(f'Need train and {o["evaluation_split"]} rows; found {len(train)} and {len(ev)}.')
        Xt,yt=X[train],y[train]; Xe,ye=X[ev],y[ev]
        if len(np.unique(yt))!=2 or len(np.unique(ye))!=2: raise CommandError('Both classes must exist in train and evaluation split.')
        cv_rows={m:[] for m in METHODS}; cv_selections={m:[] for m in METHODS if m!='all_12_features'}
        cv=StratifiedKFold(n_splits=o['folds'],shuffle=True,random_state=o['seed'])
        for fold,(itr,ite) in enumerate(cv.split(Xt,yt),1):
            scaler=StandardScaler().fit(Xt[itr]); A=scaler.transform(Xt[itr]); B=scaler.transform(Xt[ite])
            q=run_stage22_qaoa(A,yt[itr],reps_values=(1,2,3),seeds=(o['seed']+fold,),shots=o['shots'],cardinality=4,maxiter=o['maxiter'])
            cols={'all_12_features':list(range(12)),'exact_classical_optimum':q['exact_selected'],'greedy_classical':q['greedy_selected']}
            for d in ('1','2','3'): cols['qaoa_p'+d]=q['depth_summaries'][d]['best_run']['selected_features']
            for m,c in cols.items():
                cv_rows[m].append(score(A,yt[itr],B,yt[ite],c,o['seed']))
                if m!='all_12_features': cv_selections[m].append({'fold':fold,'indices':c,'names':[FEATURE_NAMES[i] for i in c]})
            rng=np.random.default_rng(o['seed']+fold*100)
            random_results=[]
            for _ in range(o['random_subsets']):
                c=sorted(rng.choice(12,4,replace=False).tolist()); random_results.append(score(A,yt[itr],B,yt[ite],c,o['seed']))
            cv_rows['random_4_feature'].append({m:float(np.mean([r[m] for r in random_results if r[m] is not None])) if any(r[m] is not None for r in random_results) else None for m in METRICS})
            self.stdout.write(f'Completed training CV fold {fold}/{o["folds"]}')
        # Final feature selection is fit on the complete training split only.
        scaler=StandardScaler().fit(Xt); A=scaler.transform(Xt); B=scaler.transform(Xe)
        qfinal=run_stage22_qaoa(A,yt,reps_values=(1,2,3),seeds=(o['seed'],),shots=o['shots'],cardinality=4,maxiter=o['maxiter'])
        final_cols={'all_12_features':list(range(12)),'exact_classical_optimum':qfinal['exact_selected'],'greedy_classical':qfinal['greedy_selected']}
        for d in ('1','2','3'): final_cols['qaoa_p'+d]=qfinal['depth_summaries'][d]['best_run']['selected_features']
        eval_rows={m:[] for m in METHODS}
        for m,c in final_cols.items(): eval_rows[m].append(score(A,yt,B,ye,c,o['seed']))
        rng=np.random.default_rng(o['seed']); random_eval=[]
        for _ in range(o['random_subsets']):
            c=sorted(rng.choice(12,4,replace=False).tolist()); random_eval.append(score(A,yt,B,ye,c,o['seed']))
        eval_rows['random_4_feature']=[{m:float(np.mean([r[m] for r in random_eval if r[m] is not None])) if any(r[m] is not None for r in random_eval) else None for m in METRICS}]
        report={'stage':'2.4','features_file':str(fp.resolve()),'train_count':len(train),'evaluation_split':o['evaluation_split'],'evaluation_count':len(ev),
          'train_class_counts':{'fake':int((yt==0).sum()),'real':int((yt==1).sum())},'evaluation_class_counts':{'fake':int((ye==0).sum()),'real':int((ye==1).sum())},
          'cv':{'method':'StratifiedKFold on train split only','folds':o['folds'],'seed':o['seed'],'metrics':summarize(cv_rows),'selected_features_by_fold':cv_selections},
          'held_out_evaluation':{'split':o['evaluation_split'],'metrics':summarize(eval_rows),'selected_features':{m:{'indices':c,'names':[FEATURE_NAMES[i] for i in c]} for m,c in final_cols.items()}},
          'qaoa':{'shots':o['shots'],'maxiter':o['maxiter'],'final_train_fit':{'exact_energy':qfinal['exact_energy'],'exact_selected':qfinal['exact_selected_names'],'depths':{d:{'best_sample_energy':qfinal['depth_summaries'][d]['best_run']['best_sample_energy'],'selected_features':qfinal['depth_summaries'][d]['best_run']['selected_names']} for d in ('1','2','3')}}},
          'limitations':['The features are handcrafted statistical descriptors, not a validated general-purpose deepfake detector.','The real and fake classes originate from different source datasets (FFHQ and 1 Million Fake Faces); source/domain cues may explain performance.','Exact and perceptual duplicate screening should be reviewed before publication.','This is local statevector QAOA simulation; no quantum advantage is established.','Use --evaluation-split test only once after freezing all choices based on training CV and validation.']}
        outdir=Path('reports'); outdir.mkdir(exist_ok=True); out=outdir/f'stage24_{o["evaluation_split"]}_report.json'; out.write_text(json.dumps(report,indent=2),encoding='utf-8')
        self.stdout.write(self.style.SUCCESS(f'Stage 2.4 report saved: {out.resolve()}'))
        for m in METHODS:
            row=eval_rows[m][0]; self.stdout.write(f'{m}: accuracy={row["accuracy"]} F1={row["f1"]} AUC={row["roc_auc"]}')
