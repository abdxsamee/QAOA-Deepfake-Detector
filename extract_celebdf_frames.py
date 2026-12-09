import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

SRC = Path(r"D:\datasets\Celeb-DF-v2")   # contains Celeb-real, YouTube-real, Celeb-synthesis
OUT = Path("datasets_video")
FRAMES_REAL, FRAMES_FAKE = 15, 15   # Celeb-DF has ~6x more fakes, so take fewer frames per fake
LIMIT_PER_CLASS = 300             # videos per class for a first test; set None to use everything
EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
FACE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

SOURCES = [("Celeb-real", 0), ("YouTube-real", 0), ("Celeb-synthesis", 1)]   # label: 0 real, 1 fake


def group_of(folder, stem):
    # All clips of one person stay in the same split
    return "yt_" + stem if folder == "YouTube-real" else stem.split("_")[0]


def split_of(group):
    h = int(hashlib.md5(group.encode()).hexdigest(), 16) % 100
    return "train" if h < 70 else "valid" if h < 85 else "test"


def crop_face(bgr, margin=0.3):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    faces = FACE.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    m = int(margin * max(w, h))
    return bgr[max(0, y - m):y + h + m, max(0, x - m):x + w + m]


# Collect videos per class
by_label = {0: [], 1: []}
for folder, label in SOURCES:
    for v in sorted((SRC / folder).glob("*")):
        if v.suffix.lower() in EXTS:
            by_label[label].append((folder, v))

rng = random.Random(42)
for label in by_label:
    rng.shuffle(by_label[label])
    if LIMIT_PER_CLASS:
        by_label[label] = by_label[label][:LIMIT_PER_CLASS]
print("Videos:", {k: len(v) for k, v in by_label.items()})

rows, done = [], 0
for label, videos in by_label.items():
    n_frames = FRAMES_REAL if label == 0 else FRAMES_FAKE
    label_name = "real" if label == 0 else "fake"
    for folder, video in videos:
        vid = f"{folder}_{video.stem}"
        group = group_of(folder, video.stem)
        split = split_of(group)
        cap = cv2.VideoCapture(str(video))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total <= 0:
            continue
        for idx in np.linspace(0, total - 1, n_frames).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, bgr = cap.read()
            if not ok:
                continue
            crop = crop_face(bgr)
            if crop is None or crop.size == 0:
                continue
            out_dir = OUT / "frames" / split / label_name
            out_dir.mkdir(parents=True, exist_ok=True)
            path = out_dir / f"{vid}__{int(idx):06d}.jpg"
            cv2.imwrite(str(path), crop)
            rows.append({"image_path": str(path.resolve()), "label": label,
                         "split": split, "video_id": vid, "group": group})
        cap.release()
        done += 1
        if done % 20 == 0:
            print(f"{done} videos processed, {len(rows)} face frames")

OUT.mkdir(exist_ok=True)
with open(OUT / "manifest_video.jsonl", "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")

print("Frames:", len(rows))
print("By split/label:", dict(Counter((r["split"], r["label"]) for r in rows)))