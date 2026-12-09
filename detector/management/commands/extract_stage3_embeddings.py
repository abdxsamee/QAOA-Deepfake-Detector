"""Extract ImageNet-pretrained ResNet18 embeddings and pHash audit values."""
from pathlib import Path
import json, hashlib
import numpy as np
from PIL import Image, ImageFile
from django.core.management.base import BaseCommand, CommandError

class Command(BaseCommand):
    help = 'Extract 512-dimensional ResNet18 pooled embeddings for manifest images.'
    def add_arguments(self,p):
        p.add_argument('--manifest',default='datasets_stage24/manifest.jsonl')
        p.add_argument('--output',default='datasets_stage3/resnet18_embeddings.npz')
        p.add_argument('--batch-size',type=int,default=32)
        p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
        p.add_argument('--limit',type=int,default=0,help='Optional first-N diagnostic limit; 0 means all records.')
    def handle(self,*a,**o):
        try:
            import torch
            from torch.utils.data import Dataset, DataLoader
            from torchvision.models import resnet18, ResNet18_Weights
            import imagehash
        except Exception as e: raise CommandError('Install Stage 3 dependencies first (see requirements-stage3.txt). '+str(e))
        mp=Path(o['manifest'])
        if not mp.exists(): raise CommandError(f'Manifest not found: {mp}; run import_kaggle_splits first.')
        rows=[json.loads(x) for x in mp.read_text(encoding='utf-8').splitlines() if x.strip()]
        if o['limit']>0: rows=rows[:o['limit']]
        device='cuda' if o['device']=='auto' and torch.cuda.is_available() else ('cpu' if o['device']=='auto' else o['device'])
        if device=='cuda' and not torch.cuda.is_available(): raise CommandError('CUDA requested but torch.cuda.is_available() is false.')
        weights=ResNet18_Weights.DEFAULT; transform=weights.transforms()
        ImageFile.LOAD_TRUNCATED_IMAGES=True
        class Images(Dataset):
            def __len__(self): return len(rows)
            def __getitem__(self,i):
                r=rows[i]
                try:
                    with Image.open(r['image_path']) as im:
                        im=im.convert('RGB'); ph=str(imagehash.phash(im)); tensor=transform(im)
                    return tensor,ph,''
                except Exception as e: return torch.zeros(3,224,224), '', str(e)[:200]
        loader=DataLoader(Images(),batch_size=o['batch_size'],shuffle=False,num_workers=0)
        model=resnet18(weights=weights); model.fc=torch.nn.Identity(); model.eval().to(device)
        vecs=[]; hashes=[]; good=[]; errors=[]; done=0
        with torch.inference_mode():
            for xb,hb,eb in loader:
                xb=xb.to(device)
                z=model(xb).cpu().numpy().astype('float32')
                for j in range(len(hb)):
                    err=eb[j]
                    if err:
                        errors.append({'image_path':rows[done+j]['image_path'],'error':err}); continue
                    vecs.append(z[j]); hashes.append(hb[j]); good.append(rows[done+j])
                done+=len(hb)
                self.stdout.write(f'Processed {done:,}/{len(rows):,}; embeddings {len(good):,}; errors {len(errors):,}')
        op=Path(o['output']); op.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(op,X=np.asarray(vecs,dtype=np.float32),y=np.asarray([r['label'] for r in good],dtype=np.int8),
            split=np.asarray([r['split'] for r in good]),ids=np.asarray([r['id'] for r in good]),
            original_paths=np.asarray([r['original_path'] for r in good]),image_paths=np.asarray([r['image_path'] for r in good]),
            phash=np.asarray(hashes),model=np.asarray(['torchvision ResNet18 ImageNet1K_V1; fc replaced by Identity']),
            preprocessing=np.asarray([str(weights.transforms())]))
        # pHash collision groups are exact hash matches; near matches require a threshold-based review.
        from collections import defaultdict
        groups=defaultdict(list)
        for r,h in zip(good,hashes): groups[h].append({'split':r['split'],'label':r['label_str'],'path':r['image_path']})
        collisions={h:v for h,v in groups.items() if len(v)>1}
        audit={'stage':'3 perceptual-hash audit','records':len(good),'errors':len(errors),'exact_phash_collision_groups':len(collisions),
               'collision_examples':list(collisions.items())[:100], 'error_examples':errors[:100],
               'note':'pHash exact collisions are a screening signal, not proof of duplicates; inspect Hamming-distance pairs for near duplicates.'}
        op.with_name('stage3_embedding_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
        self.stdout.write(self.style.SUCCESS(f'Saved {len(good):,} embeddings ({len(vecs[0]) if vecs else 0} dimensions) to {op.resolve()}; errors={len(errors)}'))
