"""Fine-tune ImageNet ResNet18 on the existing Kaggle train split and export embeddings.

This is an in-domain experiment only: the Kaggle real/fake labels are confounded
with FFHQ vs 1 Million Fake Faces source datasets.
"""
from pathlib import Path
import json, random
import numpy as np
from PIL import Image, ImageFile
from django.core.management.base import BaseCommand, CommandError

class Command(BaseCommand):
    help = 'Fine-tune ResNet18 on manifest train images; select checkpoint using valid only; export embeddings.'
    def add_arguments(self, p):
        p.add_argument('--manifest', default='datasets_stage24/manifest.jsonl')
        p.add_argument('--output-dir', default='datasets_stage4')
        p.add_argument('--epochs', type=int, default=5)
        p.add_argument('--batch-size', type=int, default=32)
        p.add_argument('--lr', type=float, default=1e-4)
        p.add_argument('--weight-decay', type=float, default=1e-4)
        p.add_argument('--patience', type=int, default=2)
        p.add_argument('--device', choices=['auto','cpu','cuda'], default='auto')
        p.add_argument('--num-workers', type=int, default=0)
        p.add_argument('--seed', type=int, default=2026)
        p.add_argument('--limit-train', type=int, default=0, help='Diagnostic only; 0 uses all train images.')
        p.add_argument('--limit-valid', type=int, default=0, help='Diagnostic only; 0 uses all validation images.')
    def handle(self, *args, **o):
        try:
            import torch
            from torch import nn
            from torch.utils.data import Dataset, DataLoader
            from torchvision.models import resnet18, ResNet18_Weights
        except Exception as e:
            raise CommandError('Install Stage 3 dependencies from requirements-stage3.txt. '+str(e))
        mp=Path(o['manifest'])
        if not mp.exists(): raise CommandError(f'Manifest not found: {mp}')
        rows=[json.loads(x) for x in mp.read_text(encoding='utf-8').splitlines() if x.strip()]
        train=[r for r in rows if r.get('split')=='train']; valid=[r for r in rows if r.get('split')=='valid']; test=[r for r in rows if r.get('split')=='test']
        if not train or not valid or not test: raise CommandError(f'Requires train, valid and test records; got {len(train)}, {len(valid)}, {len(test)}')
        

        seed=o['seed']
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        def stratified_limit(records, limit, seed):
            if limit <= 0:
                return records

            limit = min(limit, len(records))
            rng = random.Random(seed)

            labels = sorted(set(int(r['label']) for r in records))
            base, remainder = divmod(limit, len(labels))

            selected = []
            remaining = []

            for label in labels:
                group = [r for r in records if int(r['label']) == label]
                rng.shuffle(group)

                take = min(base, len(group))
                selected.extend(group[:take])
                remaining.extend(group[take:])

            needed = limit - len(selected)

            if needed > 0:
                selected.extend(rng.sample(remaining, needed))

            rng.shuffle(selected)
            return selected

        train = stratified_limit(train, o['limit_train'], seed)
        valid = stratified_limit(valid, o['limit_valid'], seed + 1)

        self.stdout.write(
            f"Training labels: {dict(__import__('collections').Counter(int(r['label']) for r in train))}"
        )
        self.stdout.write(
            f"Validation labels: {dict(__import__('collections').Counter(int(r['label']) for r in valid))}"
        )



        if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
        device='cuda' if o['device']=='auto' and torch.cuda.is_available() else ('cpu' if o['device']=='auto' else o['device'])
        if device=='cuda' and not torch.cuda.is_available(): raise CommandError('CUDA requested but unavailable.')
        weights=ResNet18_Weights.DEFAULT
        base_transform=weights.transforms()
        # Keep ImageNet normalization, adding conservative train-only augmentation.
        from torchvision import transforms
        train_transform=transforms.Compose([transforms.RandomResizedCrop(224,scale=(0.85,1.0)),transforms.RandomHorizontalFlip(),transforms.ToTensor(),transforms.Normalize(mean=weights.transforms().mean,std=weights.transforms().std)])
        eval_transform=base_transform
        ImageFile.LOAD_TRUNCATED_IMAGES=True
        class ImgDS(Dataset):
            def __init__(self, recs, training=False): self.recs=recs; self.tf=train_transform if training else eval_transform
            def __len__(self): return len(self.recs)
            def __getitem__(self,i):
                r=self.recs[i]
                try:
                    with Image.open(r['image_path']) as im: x=self.tf(im.convert('RGB'))
                    return x, int(r['label']), i
                except Exception as e: raise RuntimeError(f"Cannot read {r['image_path']}: {e}")
        def loader(recs,training=False):
            return DataLoader(ImgDS(recs,training),batch_size=o['batch_size'],shuffle=training,num_workers=o['num_workers'],pin_memory=(device=='cuda'))
        model=resnet18(weights=weights)
        model.fc=nn.Linear(model.fc.in_features,2)
        model=model.to(device)
        criterion=nn.CrossEntropyLoss()
        optimizer=torch.optim.AdamW(model.parameters(),lr=o['lr'],weight_decay=o['weight_decay'])
        out=Path(o['output_dir']); out.mkdir(parents=True,exist_ok=True)
        best_path=out/'resnet18_stage4_best.pt'; best_loss=float('inf'); bad=0; history=[]
        for epoch in range(1,o['epochs']+1):
            model.train(); loss_sum=0; correct=total=0
            for xb,yb,_ in loader(train,True):
                xb=xb.to(device); yb=yb.to(device); optimizer.zero_grad(set_to_none=True)
                logits=model(xb); loss=criterion(logits,yb); loss.backward(); optimizer.step()
                loss_sum+=loss.item()*len(yb); correct+=(logits.argmax(1)==yb).sum().item(); total+=len(yb)
            model.eval(); vloss=0; vcorr=vtotal=0
            with torch.inference_mode():
                for xb,yb,_ in loader(valid):
                    xb=xb.to(device); yb=yb.to(device); logits=model(xb); loss=criterion(logits,yb)
                    vloss+=loss.item()*len(yb); vcorr+=(logits.argmax(1)==yb).sum().item(); vtotal+=len(yb)
            rec={'epoch':epoch,'train_loss':loss_sum/max(total,1),'train_accuracy':correct/max(total,1),'valid_loss':vloss/max(vtotal,1),'valid_accuracy':vcorr/max(vtotal,1)}
            history.append(rec); self.stdout.write(json.dumps(rec))
            if rec['valid_loss'] < best_loss:
                best_loss=rec['valid_loss']; bad=0
                torch.save({'state_dict':model.state_dict(),'epoch':epoch,'valid_loss':best_loss,'seed':seed},best_path)
            else:
                bad+=1
                if bad>=o['patience']: break
        checkpoint=torch.load(best_path,map_location=device,weights_only=False); model.load_state_dict(checkpoint['state_dict']); model.eval()
        # Replace classifier with identity to export 512-D pooled feature vectors.
        model.fc=nn.Identity()
        all_rows=train+valid+test; all_vec=[]; kept=[]; errors=[]
        class IndexedDS(Dataset):
            def __len__(self): return len(all_rows)
            def __getitem__(self,i):
                r=all_rows[i]
                try:
                    with Image.open(r['image_path']) as im: return eval_transform(im.convert('RGB')), i, ''
                except Exception as e: return torch.zeros(3,224,224),i,str(e)[:250]
        dl=DataLoader(IndexedDS(),batch_size=o['batch_size'],shuffle=False,num_workers=o['num_workers'],pin_memory=(device=='cuda'))
        with torch.inference_mode():
            for xb,idxs,errs in dl:
                z=model(xb.to(device)).cpu().numpy().astype('float32')
                for j,idx in enumerate(idxs.tolist()):
                    if errs[j]: errors.append({'image_path':all_rows[idx]['image_path'],'error':errs[j]})
                    else: all_vec.append(z[j]); kept.append(all_rows[idx])
                self.stdout.write(f'Embedding extraction: {len(kept):,}/{len(all_rows):,}; errors={len(errors):,}')
        emb=out/'resnet18_finetuned_embeddings.npz'
        np.savez_compressed(emb,X=np.asarray(all_vec,dtype=np.float32),y=np.asarray([r['label'] for r in kept],dtype=np.int8),
            split=np.asarray([r['split'] for r in kept]),ids=np.asarray([r.get('id','') for r in kept]),
            original_paths=np.asarray([r.get('original_path','') for r in kept]),image_paths=np.asarray([r['image_path'] for r in kept]),
            model=np.asarray(['ResNet18 ImageNet-pretrained then fine-tuned on Kaggle train split; best checkpoint by validation loss']),
            preprocessing=np.asarray([str(eval_transform)]))
        report={'stage':'4','experiment':'fine-tuned ResNet18 on existing Kaggle split','device':device,'seed':seed,
          'train_images_used':len(train),'validation_images_used_for_checkpoint_selection':len(valid),'test_images_embedded_not_used_for_training_or_selection':len(test),
          'best_epoch':checkpoint['epoch'],'best_validation_loss':checkpoint['valid_loss'],'epochs_completed':len(history),
          'history':history,'checkpoint':str(best_path.resolve()),'embeddings':str(emb.resolve()),'embedding_count':len(kept),'embedding_errors':errors[:100],
          'limitations':['The Kaggle real class is sourced from FFHQ and fake class from 1 Million Fake Faces; label and source are confounded.','This is an in-domain benchmark, not source-independent deepfake detection.','Validation is used for checkpoint selection and later model comparison; test must remain untouched until final evaluation.','Fine-tuning does not establish quantum advantage; QAOA remains a simulated feature-selection baseline.']}
        (out/'stage4_training_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        self.stdout.write(self.style.SUCCESS(f"Stage 4 complete. Embeddings: {emb.resolve()}"))
