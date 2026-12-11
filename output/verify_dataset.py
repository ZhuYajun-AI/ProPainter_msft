import json
import zipfile
from collections import defaultdict

ZIP = "/data2/datasets/youtube-vos/train.zip"
zf = zipfile.ZipFile(ZIP)
names = zf.namelist()

img = defaultdict(int)
ann = defaultdict(int)
for n in names:
    if n.startswith("train/JPEGImages/") and n.lower().endswith(".jpg"):
        vid = n.split("/")[2]
        img[vid] += 1
    elif n.startswith("train/Annotations/") and n.lower().endswith(".png"):
        vid = n.split("/")[2]
        ann[vid] += 1

# meta.json inside zip
meta = json.loads(zf.read("train/meta.json"))
print("meta top keys:", list(meta.keys())[:10])
vids = meta.get("videos")
print("meta num videos:", len(vids) if vids else "N/A")
if vids:
    k = list(vids.keys())[0]
    print("sample meta video entry:", k, "->", vids[k])
zf.close()

counts = sorted(img.values())
print("num videos (img):", len(img))
print("frame count min/median/max:", counts[0], counts[len(counts)//2], counts[-1])
print("total images:", sum(img.values()), "total annotations:", sum(ann.values()))

need = 10 + 6
ok = [v for v, c in img.items() if c > need]
print(f"videos with > {need} frames (usable):", len(ok))
print(f"videos with <= {need} frames (skipped):", len(img) - len(ok))

mismatch = [v for v in img if img[v] != ann.get(v, 0)]
print("videos where img != ann count:", len(mismatch), mismatch[:5])
