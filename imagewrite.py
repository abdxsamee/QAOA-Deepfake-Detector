import json, os
from pathlib import Path

src = Path("datasets_stage24/manifest.jsonl")
dst = Path("datasets_stage24/manifest_E.jsonl")        # new file, so the original is kept as a backup
old = r"C:\Users\Lenovo\Downloads\datasets"
new = r"E:\datasets"

rows = [json.loads(l) for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]
changed = missing = 0
for r in rows:
    p = r["image_path"]
    if os.path.normcase(p).startswith(os.path.normcase(old)):
        r["image_path"] = new + p[len(old):]
        changed += 1
    if not os.path.exists(r["image_path"]):
        missing += 1

print(f"rows={len(rows)}  rewritten={changed}  missing_after_fix={missing}")
if missing == 0:
    dst.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    print("wrote", dst)
else:
    print("NOT written: fix the missing files first")