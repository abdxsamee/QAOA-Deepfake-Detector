"""Import a Kaggle real-vs-fake train/valid/test folder+CSV dataset without copying images."""
from pathlib import Path
import csv, hashlib, json
from django.core.management.base import BaseCommand, CommandError
from PIL import Image, UnidentifiedImageError

class Command(BaseCommand):
    help = "Validate Kaggle train.csv/valid.csv/test.csv and write a provenance-preserving Stage 2.4 manifest."
    def add_arguments(self, p):
        p.add_argument('--dataset-root', required=True, help='Folder containing train.csv, valid.csv, test.csv and image folders')
        p.add_argument('--output', default='datasets_stage24/manifest.jsonl')
        p.add_argument('--hash-images', action='store_true', help='Calculate SHA-256 for all files (slow, recommended)')
    def handle(self, *args, **o):
        root=Path(o['dataset_root']).expanduser().resolve()
        if not root.is_dir(): raise CommandError(f'Dataset root not found: {root}')
        rows=[]; missing=[]; invalid=[]; hashes={}; overlap={'valid_train_id':0,'test_train_id':0,'valid_train_original_path':0,'test_train_original_path':0}
        seen_ids={'train':set(),'valid':set(),'test':set()}; seen_orig={'train':set(),'valid':set(),'test':set()}
        for split in ('train','valid','test'):
            csv_path=root/f'{split}.csv'
            if not csv_path.exists(): raise CommandError(f'Missing CSV: {csv_path}')
            with csv_path.open('r',encoding='utf-8-sig',newline='') as f:
                reader=csv.DictReader(f)
                required={'original_path','id','label','label_str','path'}
                if not reader.fieldnames or not required.issubset(set(reader.fieldnames)):
                    raise CommandError(f'{csv_path.name} needs columns {sorted(required)}; found {reader.fieldnames}')
                for line,r in enumerate(reader,2):
                    label_str=(r.get('label_str') or '').strip().lower()
                    if label_str not in ('real','fake'): invalid.append({'split':split,'line':line,'reason':'unknown label_str'}); continue
                    label=1 if label_str=='real' else 0
                    try:
                        if int(r.get('label')) != label: raise ValueError('label and label_str disagree')
                    except Exception as e: invalid.append({'split':split,'line':line,'reason':str(e)}); continue
                    rel=Path((r.get('path') or '').replace('\\','/'))
                    candidates=[root/'real_vs_fake'/'real-vs-fake'/rel,root/'real-vs-fake'/rel,root/rel]
                    image=next((x.resolve() for x in candidates if x.is_file()),None)
                    if image is None: missing.append({'split':split,'path':str(rel)}); continue
                    try:
                        with Image.open(image) as im: im.verify()
                    except (OSError,UnidentifiedImageError,ValueError) as e:
                        invalid.append({'split':split,'path':str(rel),'reason':str(e)[:200]}); continue
                    rec={'split':split,'label':label,'label_str':label_str,'id':(r.get('id') or '').strip(),
                         'original_path':(r.get('original_path') or '').strip(),'relative_path':rel.as_posix(),'image_path':str(image)}
                    if o['hash_images']:
                        h=hashlib.sha256()
                        with image.open('rb') as f:
                            for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
                        rec['sha256']=h.hexdigest(); hashes.setdefault(rec['sha256'],[]).append({'split':split,'label':label_str,'path':str(rel)})
                    rows.append(rec); seen_ids[split].add(rec['id']); seen_orig[split].add(rec['original_path'])
        for a,b in (('train','valid'),('train','test')):
            overlap[f'{b}_train_id']=len(seen_ids[a]&seen_ids[b]); overlap[f'{b}_train_original_path']=len(seen_orig[a]&seen_orig[b])
        counts={s:{k:sum(1 for x in rows if x['split']==s and x['label_str']==k) for k in ('real','fake')} for s in ('train','valid','test')}
        out=Path(o['output']); out.parent.mkdir(parents=True,exist_ok=True)
        with out.open('w',encoding='utf-8') as f:
            for row in rows: f.write(json.dumps(row,ensure_ascii=False)+'\n')
        dup={h:v for h,v in hashes.items() if len(v)>1}
        audit={'stage':'2.4 dataset import','dataset_root':str(root),'manifest':str(out.resolve()),'records_imported':len(rows),'counts':counts,
               'missing_files':len(missing),'invalid_records_or_images':len(invalid),'metadata_overlap':overlap,
               'exact_duplicate_hash_groups':len(dup) if o['hash_images'] else None,'hashing_enabled':o['hash_images'],
               'missing_examples':missing[:20],'invalid_examples':invalid[:20],'duplicate_examples':list(dup.items())[:20],
               'notes':['CSV index column H1 is ignored.','Images are referenced in place; they are not copied.','Zero metadata overlap does not rule out resized/recompressed duplicates.']}
        audit_path=out.with_name('stage24_dataset_audit.json'); audit_path.write_text(json.dumps(audit,indent=2),encoding='utf-8')
        self.stdout.write(json.dumps(audit,indent=2))
        if missing or invalid: self.stderr.write(self.style.WARNING('Import completed with missing/invalid rows; review the audit before experiments.'))
