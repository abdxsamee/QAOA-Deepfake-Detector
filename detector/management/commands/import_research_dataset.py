from pathlib import Path
import csv, hashlib, shutil
from django.core.management.base import BaseCommand, CommandError
from detector.services.dataset import IMAGE_EXTENSIONS

class Command(BaseCommand):
    help = 'Import real/fake image folders into datasets/ with provenance metadata.'
    def add_arguments(self, parser):
        parser.add_argument('--real-source', required=True)
        parser.add_argument('--fake-source', required=True)
        parser.add_argument('--source-name', required=True)
        parser.add_argument('--source-url', default='')
        parser.add_argument('--generator', default='')
        parser.add_argument('--group-prefix', default='')
        parser.add_argument('--limit-per-class', type=int, default=0)
    def handle(self,*args,**opts):
        root=Path.cwd()/'datasets'; manifest=root/'dataset_sources.csv'; root.mkdir(exist_ok=True)
        rows=[]
        if manifest.exists():
            with manifest.open('r',encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
        known={r.get('stored_path') for r in rows}; imported=0
        for label,arg in [('real','real_source'),('fake','fake_source')]:
            src=Path(opts[arg]).expanduser().resolve()
            if not src.is_dir(): raise CommandError(f'{label} source folder not found: {src}')
            files=sorted(p for p in src.rglob('*') if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
            if opts['limit_per_class']: files=files[:opts['limit_per_class']]
            for p in files:
                digest=hashlib.sha256(p.read_bytes()).hexdigest()
                rel=Path(label)/f"{opts['source_name'].lower().replace(' ','_')}_{digest[:12]}{p.suffix.lower()}"
                target=root/rel
                if target.exists() or rel.as_posix() in known: continue
                target.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(p,target)
                group=f"{opts['group_prefix']}:{label}:{p.stem}" if opts['group_prefix'] else f"{opts['source_name']}:{label}:{p.stem}"
                rows.append({'stored_path':rel.as_posix(),'source_name':opts['source_name'],'source_url':opts['source_url'],'generator':opts['generator'],'source_group':group,'original_filename':p.name})
                known.add(rel.as_posix()); imported+=1
        with manifest.open('w',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=['stored_path','source_name','source_url','generator','source_group','original_filename']); writer.writeheader(); writer.writerows(rows)
        self.stdout.write(self.style.SUCCESS(f'Imported {imported} images. Provenance manifest: {manifest}'))
