"""Extract/cache 12 handcrafted features for all records in the Stage 2.4 manifest."""
from pathlib import Path
import json, hashlib
import numpy as np
from joblib import Parallel, delayed
from django.core.management.base import BaseCommand, CommandError
from detector.services.features import extract_features, FEATURE_NAMES

def one(row):
    try: return extract_features(row['image_path']).tolist(), None
    except Exception as e: return None, str(e)[:240]

class Command(BaseCommand):
    help='Extract the 12 Stage 2 descriptors once and cache them in a compressed NPZ file.'
    def add_arguments(self,p):
        p.add_argument('--manifest',default='datasets_stage24/manifest.jsonl')
        p.add_argument('--output',default='datasets_stage24/features.npz')
        p.add_argument('--n-jobs',type=int,default=4)
        p.add_argument('--batch-size',type=int,default=1000)
    def handle(self,*a,**o):
        mp=Path(o['manifest']); op=Path(o['output'])
        if not mp.exists(): raise CommandError(f'Manifest not found: {mp}. Run import_kaggle_splits first.')
        rows=[json.loads(x) for x in mp.read_text(encoding='utf-8').splitlines() if x.strip()]
        if not rows: raise CommandError('Manifest is empty.')
        X=[]; good=[]; errors=[]
        for start in range(0,len(rows),o['batch_size']):
            batch=rows[start:start+o['batch_size']]
            results=Parallel(n_jobs=o['n_jobs'],prefer='threads')(delayed(one)(r) for r in batch)
            for row,(vec,err) in zip(batch,results):
                if err: errors.append({'image_path':row['image_path'],'error':err})
                else: X.append(vec); good.append(row)
            self.stdout.write(f'Processed {min(start+len(batch),len(rows)):,}/{len(rows):,}; valid features {len(good):,}; errors {len(errors):,}')
        op.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(op,X=np.asarray(X,dtype=np.float32),
            y=np.asarray([r['label'] for r in good],dtype=np.int8),
            split=np.asarray([r['split'] for r in good]),
            ids=np.asarray([r['id'] for r in good]),
            original_paths=np.asarray([r['original_path'] for r in good]),
            image_paths=np.asarray([r['image_path'] for r in good]),
            feature_names=np.asarray(FEATURE_NAMES))
        errpath=op.with_name('stage24_feature_errors.json'); errpath.write_text(json.dumps(errors[:1000],indent=2),encoding='utf-8')
        self.stdout.write(self.style.SUCCESS(f'Saved {len(good):,} feature rows to {op.resolve()} ({len(errors):,} failures).'))
