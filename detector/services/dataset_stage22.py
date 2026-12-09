"""Stage 2.2 dataset provenance, integrity and research-readiness utilities."""
from pathlib import Path
import csv, hashlib
from PIL import Image, UnidentifiedImageError
from .dataset import IMAGE_EXTENSIONS


def _dhash(path):
    with Image.open(path) as im:
        im = im.convert('L').resize((9, 8))
        px = list(im.getdata())
    bits = 0
    for y in range(8):
        for x in range(8):
            bits = (bits << 1) | int(px[y*9+x] > px[y*9+x+1])
    return bits


def audit_dataset(root, near_limit=4, max_near_pairs=20000):
    root = Path(root); rows=[]; errors=[]; counts={'real':0,'fake':0}
    hashes={}; dhashes={}; source_counts={}
    provenance = root / 'dataset_sources.csv'
    provenance_map={}
    if provenance.exists():
        with provenance.open('r',encoding='utf-8-sig',newline='') as f:
            for r in csv.DictReader(f): provenance_map[r.get('stored_path','')]=r
    for label in ('real','fake'):
        folder=root/label; folder.mkdir(parents=True,exist_ok=True)
        for p in sorted(folder.rglob('*')):
            if not p.is_file() or p.suffix.lower() not in IMAGE_EXTENSIONS: continue
            rel=f'{label}/{p.relative_to(folder).as_posix()}'
            try:
                digest=hashlib.sha256(p.read_bytes()).hexdigest()
                with Image.open(p) as im:
                    im.verify()
                with Image.open(p) as im:
                    w,h=im.size; fmt=im.format or p.suffix.lstrip('.')
                dh=_dhash(p)
                meta=provenance_map.get(rel,{})
                src=meta.get('source_name') or 'user_supplied_or_untracked'
                source_counts[src]=source_counts.get(src,0)+1
                rows.append({'path':p,'relative_path':rel,'label':label,'sha256':digest,'dhash':dh,'width':w,'height':h,'format':fmt,'source_name':src,'source_url':meta.get('source_url',''),'generator':meta.get('generator',''),'source_group':meta.get('source_group','') or digest})
                counts[label]+=1
                hashes.setdefault(digest,[]).append(rel)
                dhashes.setdefault(dh,[]).append(rel)
            except (OSError,ValueError,UnidentifiedImageError) as e:
                errors.append({'file':rel,'error':str(e)[:200]})
    exact=[v for v in hashes.values() if len(v)>1]
    cross=[]
    for group in exact:
        labs={x.split('/',1)[0] for x in group}
        if len(labs)>1: cross.append(group)
    # dHash is a screening heuristic, not proof of semantic duplication.
    near=[]; items=[(r['relative_path'],r['dhash']) for r in rows]
    comparisons=0
    for i in range(len(items)):
        for j in range(i+1,len(items)):
            if comparisons>=max_near_pairs: break
            comparisons+=1
            dist=(items[i][1]^items[j][1]).bit_count()
            if 0 < dist <= near_limit: near.append({'a':items[i][0],'b':items[j][0],'hamming_distance':dist})
        if comparisons>=max_near_pairs: break
    fp='\n'.join(sorted(f"{r['relative_path']}:{r['sha256']}" for r in rows))
    fingerprint=hashlib.sha256(fp.encode()).hexdigest()
    per_class=min(counts.values())
    if per_class < 10: level='pipeline_only'
    elif per_class < 30: level='exploratory'
    elif per_class < 100: level='preliminary'
    else: level='research_candidate'
    return {'counts':counts,'total_valid':len(rows),'errors':errors,'exact_duplicate_groups':exact,'cross_class_exact_duplicates':cross,'near_duplicates':near,'near_duplicate_comparisons':comparisons,'source_counts':source_counts,'fingerprint':fingerprint,'readiness':level,'recommended_folds':min(5,per_class),'records':rows}
