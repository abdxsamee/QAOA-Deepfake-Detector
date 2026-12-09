"""Dataset discovery helpers for the real-vs-fake image folders."""
from __future__ import annotations

import os
import random
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Fixed label order: index 0 = fake, index 1 = real.
CLASS_NAMES = ["fake", "real"]

SPLIT_ALIASES = {
    "train": ["train"],
    "valid": ["valid", "val", "validation"],
    "test": ["test"],
}


def _looks_like_root(p: Path) -> bool:
    has_valid = any((p / a).is_dir() for a in SPLIT_ALIASES["valid"])
    return (p / "train").is_dir() and has_valid and (p / "test").is_dir()


def find_dataset_root(base: str | Path, max_depth: int = 5) -> Path:
    """Search below `base` for the folder that contains train/, valid/ and test/.

    This makes the path forgiving: E:\\datasets\\real_vs_fake,
    E:\\datasets\\real_vs_fake\\real_vs_fake or ...\\real-vs-fake all work.
    """
    base = Path(base)
    if not base.exists():
        raise FileNotFoundError(f"Dataset folder not found: {base}")

    queue = [(base, 0)]
    while queue:
        current, depth = queue.pop(0)
        if _looks_like_root(current):
            return current
        if depth < max_depth:
            try:
                children = sorted(c for c in current.iterdir() if c.is_dir())
            except OSError:
                continue
            queue.extend((c, depth + 1) for c in children)

    raise FileNotFoundError(
        f"Could not find a folder with train/, valid/ and test/ below {base}"
    )


def resolve_split_dir(root: str | Path, split: str) -> Path:
    for name in SPLIT_ALIASES[split]:
        p = Path(root) / name
        if p.is_dir():
            return p
    raise FileNotFoundError(f"Split '{split}' not found in {root}")


def list_split(root, split: str, max_per_class: int = 0, seed: int = 42):
    """Return (files, labels) for one split.

    max_per_class=0 means use every image. Files are shuffled with a fixed seed
    before truncation so a subset is a random sample, not the first N names.
    """
    split_dir = resolve_split_dir(root, split)
    rng = random.Random(seed)
    files, labels = [], []
    for idx, cname in enumerate(CLASS_NAMES):
        cdir = split_dir / cname
        if not cdir.is_dir():
            raise FileNotFoundError(f"Missing class folder: {cdir}")
        paths = sorted(
            os.path.join(cdir, e.name)
            for e in os.scandir(cdir)
            if e.is_file() and os.path.splitext(e.name)[1].lower() in IMG_EXTS
        )
        rng.shuffle(paths)
        if max_per_class > 0:
            paths = paths[:max_per_class]
        files.extend(paths)
        labels.extend([idx] * len(paths))
    return files, labels
