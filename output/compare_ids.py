import json
import re
import zipfile

zf = zipfile.ZipFile("/data2/datasets/youtube-vos/train.zip")
names = zf.namelist()
zf.close()

zip_ids = set(re.findall(r"train/JPEGImages/([a-f0-9]+)/", "\n".join(names)))

rep = json.load(open("/data/propainter_analyse_report/ProPainter_msft/datasets/youtube-vos/train.json"))
rep_ids = set(rep.keys())

print("zip JPEGImages videos:", len(zip_ids))
print("repo train.json videos:", len(rep_ids))
print("overlap:", len(zip_ids & rep_ids))
print("in repo but NOT in zip:", len(rep_ids - zip_ids))
print("in zip but NOT in repo:", len(zip_ids - rep_ids))
if rep_ids - zip_ids:
    print("missing sample:", sorted(rep_ids - zip_ids)[:5])
if zip_ids - rep_ids:
    print("extra sample:", sorted(zip_ids - rep_ids)[:5])

# also check one video frame count from zip vs json
vid = sorted(rep_ids)[0]
frames_in_zip = sorted(set(re.findall(r"train/JPEGImages/" + vid + r"/([0-9]+)\.jpg", "\n".join(names))))
print(f"video {vid}: json={rep[vid]}, zip frames={len(frames_in_zip)}")
