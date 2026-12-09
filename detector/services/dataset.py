"""Dataset inventory, integrity checks and reproducible fingerprinting."""
from pathlib import Path
import hashlib
from PIL import Image, UnidentifiedImageError

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def inspect_dataset(root):
    root = Path(root)
    records, errors, seen = [], [], {}
    counts = {"real": 0, "fake": 0}
    for label_name in ("real", "fake"):
        folder = root / label_name
        folder.mkdir(parents=True, exist_ok=True)
        for path in sorted(folder.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            try:
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                with Image.open(path) as image:
                    image.verify()
                with Image.open(path) as image:
                    width, height = image.size
                    fmt = image.format or path.suffix.lower().lstrip(".")
                duplicate_of = seen.get(digest)
                if duplicate_of is None:
                    seen[digest] = f"{label_name}/{path.relative_to(folder).as_posix()}"
                records.append({
                    "path": path, "label": 0 if label_name == "real" else 1,
                    "label_name": label_name, "relative_path": f"{label_name}/{path.relative_to(folder).as_posix()}",
                    "sha256": digest, "width": width, "height": height,
                    "format": fmt, "duplicate_of": duplicate_of,
                })
                counts[label_name] += 1
            except (OSError, UnidentifiedImageError, ValueError) as exc:
                errors.append({"file": str(path.relative_to(root)), "error": str(exc)[:240]})
    fingerprint_source = "\n".join(sorted(f"{r['relative_path']}:{r['sha256']}" for r in records))
    fingerprint = hashlib.sha256(fingerprint_source.encode("utf-8")).hexdigest()
    duplicates = [r for r in records if r["duplicate_of"]]
    return {
        "records": records, "errors": errors, "duplicates": duplicates,
        "counts": counts, "fingerprint": fingerprint,
        "total_valid": len(records),
    }
