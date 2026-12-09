"""Create a reproducible random, balanced Stage 2.3 sample from source folders."""
from pathlib import Path
import csv, hashlib, random, shutil
from django.core.management.base import BaseCommand, CommandError
from detector.services.dataset import IMAGE_EXTENSIONS

class Command(BaseCommand):
    help = "Build a separate fixed-seed random sample (default 500 real + 500 fake)."
    def add_arguments(self, parser):
        parser.add_argument("--real-source", required=True)
        parser.add_argument("--fake-source", required=True)
        parser.add_argument("--output", default="datasets_stage23")
        parser.add_argument("--limit-per-class", type=int, default=500)
        parser.add_argument("--seed", type=int, default=2026)
        parser.add_argument("--source-name", default="Kaggle 140K Real and Fake Faces")
        parser.add_argument("--source-url", default="")
    def handle(self, *args, **opts):
        if opts["limit_per_class"] < 1:
            raise CommandError("--limit-per-class must be at least 1")
        out = (Path.cwd() / opts["output"]).resolve()
        if out.exists() and any(out.iterdir()):
            raise CommandError(f"Output folder is not empty: {out}. Choose a new --output folder or back it up first.")
        out.mkdir(parents=True, exist_ok=True)
        rng = random.Random(opts["seed"])
        rows = []
        for label, key in (("real", "real_source"), ("fake", "fake_source")):
            src = Path(opts[key]).expanduser().resolve()
            if not src.is_dir():
                raise CommandError(f"{label} source folder not found: {src}")
            files = sorted(p for p in src.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
            if len(files) < opts["limit_per_class"]:
                raise CommandError(f"{label}: found {len(files)} supported images, need {opts['limit_per_class']}.")
            chosen = sorted(rng.sample(files, opts["limit_per_class"]), key=lambda p: str(p).lower())
            target_dir = out / label
            target_dir.mkdir(parents=True, exist_ok=True)
            for index, src_file in enumerate(chosen, 1):
                digest = hashlib.sha256(src_file.read_bytes()).hexdigest()
                target_name = f"{index:04d}_{digest[:12]}{src_file.suffix.lower()}"
                target = target_dir / target_name
                shutil.copy2(src_file, target)
                rows.append({
                    "stored_path": f"{label}/{target_name}",
                    "label": label,
                    "source_name": opts["source_name"],
                    "source_url": opts["source_url"],
                    "source_group": digest,
                    "original_filename": src_file.name,
                    "sha256": digest,
                    "sampling_method": "random_without_replacement",
                    "random_seed": opts["seed"],
                })
        manifest = out / "dataset_sources.csv"
        with manifest.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader(); writer.writerows(rows)
        self.stdout.write(self.style.SUCCESS(
            f"Created {opts['limit_per_class']} real + {opts['limit_per_class']} fake images in {out}\n"
            f"Seed: {opts['seed']} | Manifest: {manifest}"
        ))
