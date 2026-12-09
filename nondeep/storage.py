"""Save analysis results to disk and copy them to a second folder.

Settings (all optional, in settings.py):
    DETECTOR_RESULTS_DIR = BASE_DIR / "detector_results"   # primary save location
    DETECTOR_COPY_DIR    = r"D:\\Backup\\nondeep_results"   # second folder (None = no copy)
"""
import base64
import json
import shutil
import uuid
from datetime import datetime
from pathlib import Path

from django.conf import settings
from PIL import Image

EXT = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}


def _results_dir() -> Path:
    return Path(getattr(settings, "NONDEEP_RESULTS_DIR", Path(settings.BASE_DIR) / "detector_results"))


def _copy_dir():
    d = getattr(settings, "NONDEEP_COPY_DIR", None)
    return Path(d) if d else None


def _slug(title: str) -> str:
    return "".join(c.lower() if c.isalnum() else "_" for c in title).strip("_")


def save_result(upload, result) -> dict:
    """Write original image, panel PNGs and results.json to a new run folder, then copy it.

    Returns {"run_id", "folder", "copy_folder", "copy_error"}. Never raises on copy failure,
    so the analysis page still renders.
    """
    run_id = f"{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}"
    folder = _results_dir() / run_id
    folder.mkdir(parents=True, exist_ok=True)

    # Original upload (named by us, never by the user-supplied filename)
    upload.seek(0)
    fmt = Image.open(upload).format
    upload.seek(0)
    (folder / f"original{EXT.get(fmt, '.img')}").write_bytes(upload.read())

    # Panels: decode the data URIs back into PNG files
    panel_files = {}
    for title, uri in result["panels"].items():
        name = f"{_slug(title)}.png"
        (folder / name).write_bytes(base64.b64decode(uri.split(",", 1)[1]))
        panel_files[title] = name

    (folder / "results.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "created": datetime.now().isoformat(timespec="seconds"),
                "metrics": dict(result["metrics"]),
                "flags": result["flags"],
                "panel_files": panel_files,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    info = {"run_id": run_id, "folder": str(folder), "copy_folder": None, "copy_error": None}

    target_root = _copy_dir()
    if target_root:
        try:
            target = target_root / run_id
            target_root.mkdir(parents=True, exist_ok=True)
            shutil.copytree(folder, target)
            info["copy_folder"] = str(target)
        except OSError as e:
            info["copy_error"] = f"Saved, but copying to {target_root} failed: {e}"
    return info