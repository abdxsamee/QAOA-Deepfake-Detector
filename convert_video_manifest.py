import hashlib
import json
from pathlib import Path

SRC = Path("datasets_video/manifest_video.jsonl")
DST = Path("datasets_video/manifest_video_compat.jsonl")
FRAMES = Path("datasets_video/frames").resolve()

n = 0
with SRC.open(encoding="utf-8") as fin, DST.open("w", encoding="utf-8") as fout:
    for line in fin:
        r = json.loads(line)
        p = Path(r["image_path"])
        is_real = (r["label"] == 0)                  # my old convention: 0 = real
        row = {
            "split": r["split"],
            "label": 1 if is_real else 0,            # original convention: 1 = real, 0 = fake
            "label_str": "real" if is_real else "fake",
            "id": p.stem,
            "original_path": r["video_id"],
            "relative_path": p.resolve().relative_to(FRAMES).as_posix(),
            "image_path": str(p),
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "video_id": r["video_id"],               # extra keys, harmless
            "group": r["group"],
        }
        fout.write(json.dumps(row) + "\n")
        n += 1
print("Converted", n, "rows ->", DST)