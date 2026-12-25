"""Usage:  python test_videos.py "D:\path\to\folder_of_videos" """
import os, sys
from pathlib import Path

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "qaoa_project.settings")
import django
django.setup()
from resnet.views import _analyze_video, NoFaceError


class F:
    def __init__(self, p): self.name, self.p = p.name, p
    def chunks(self, n=1 << 20):
        with open(self.p, "rb") as f:
            while True:
                b = f.read(n)
                if not b: break
                yield b


for v in sorted(Path(sys.argv[1]).iterdir()):
    if v.suffix.lower() not in {".mp4", ".mov", ".avi", ".mkv", ".webm"}:
        continue
    try:
        r = _analyze_video(F(v))
        share = r["fake_frames"] / r["frames_analyzed"]
        print(f"{v.name:32s} fake frames {r['fake_frames']:>2d}/{r['frames_analyzed']:<2d} ({share:4.0%})")
    except NoFaceError:
        print(f"{v.name:32s} no face found")
    except Exception as e:
        print(f"{v.name:32s} error: {e}")