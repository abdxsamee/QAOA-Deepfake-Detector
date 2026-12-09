SRC = "datasets_stage24/manifest.jsonl"
DST = "datasets_stage24/manifest_fixed.jsonl"

text = open(SRC, encoding="utf-8").read()

# Handles all the ways the drive can be written in the file
text = text.replace("E:\\\\datasets", "D:\\\\datasets")   # JSON-escaped:  E:\\datasets
text = text.replace("E:\\datasets", "D:\\datasets")       # single backslash
text = text.replace("E:/datasets", "D:/datasets")         # forward slashes

open(DST, "w", encoding="utf-8").write(text)
print("Saved:", DST)
print("Remaining E: paths:", text.count("E:"))