"""Report cross-split perceptual-hash pairs within a Hamming-distance threshold."""
from pathlib import Path
import json
import numpy as np
from django.core.management.base import BaseCommand, CommandError
class Command(BaseCommand):
    help='Audit near-duplicate image candidates using perceptual-hash Hamming distance.'
    def add_arguments(self,p):
        p.add_argument('--embeddings',default='datasets_stage3/resnet18_embeddings.npz'); p.add_argument('--max-distance',type=int,default=4); p.add_argument('--max-pairs',type=int,default=100000)
    def handle(self,*a,**o):
        fp=Path(o['embeddings'])
        if not fp.exists(): raise CommandError(f'Not found: {fp}')
        z=np.load(fp,allow_pickle=False); hs=z['phash'].astype(str); sp=z['split'].astype(str); paths=z['image_paths'].astype(str); labels=z['y']
        vals=[int(h,16) for h in hs]; pairs=[]
        # O(N^2): intended for a bounded audit subset; refuse an accidental 140k all-pairs run.
        if len(vals)>15000: raise CommandError(f'{len(vals)} hashes: all-pairs audit is O(N^2). Run on a diagnostic subset <=15000 or use a BK-tree implementation.')
        for i in range(len(vals)):
            for j in range(i+1,len(vals)):
                if sp[i]==sp[j]: continue
                d=(vals[i]^vals[j]).bit_count()
                if d<=o['max_distance']:
                    pairs.append({'distance':d,'split_a':sp[i],'split_b':sp[j],'label_a':int(labels[i]),'label_b':int(labels[j]),'path_a':paths[i],'path_b':paths[j]})
                    if len(pairs)>=o['max_pairs']: break
            if len(pairs)>=o['max_pairs']: break
        dest=fp.with_name('stage3_phash_near_duplicate_candidates.json'); dest.write_text(json.dumps({'threshold':o['max_distance'],'pairs_found':len(pairs),'pairs':pairs},indent=2),encoding='utf-8')
        self.stdout.write(self.style.SUCCESS(f'Found {len(pairs)} candidate pairs; review {dest.resolve()} manually.'))
