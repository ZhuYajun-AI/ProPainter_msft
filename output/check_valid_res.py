import os
import struct
from collections import Counter

VALID = "/data2/datasets/youtube-vos/valid"
JPEG = os.path.join(VALID, "JPEGImages")
ANN = os.path.join(VALID, "Annotations")


def jpeg_size(path):
    with open(path, "rb") as f:
        data = f.read()
    i = 2
    while i < len(data):
        if data[i] != 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
                      0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            h, w = struct.unpack(">HH", data[i + 5:i + 9])
            return w, h
        if marker in (0xD8, 0xD9) or 0xD0 <= marker <= 0xD7:
            i += 2
        else:
            seglen = struct.unpack(">H", data[i + 2:i + 4])[0]
            i += 2 + seglen
    return None


videos = sorted(os.listdir(JPEG))
print("valid videos:", len(videos))
res = Counter()
examples = {}
for v in videos:
    frames = sorted(os.listdir(os.path.join(JPEG, v)))
    size = jpeg_size(os.path.join(JPEG, v, frames[0]))
    res[size] += 1
    if size not in examples:
        examples[size] = (v, len(frames))
print("resolution distribution:")
for size, cnt in sorted(res.items(), key=lambda x: -x[1]):
    ex = examples[size]
    print(f"  {size[0]}x{size[1]}: {cnt} videos (e.g. {ex[0]}, {ex[1]} frames)")

# find 720p and 1080p candidates (>=720 height, >=1080 height)
def find_by_height(minh):
    out = []
    for v in videos:
        frames = sorted(os.listdir(os.path.join(JPEG, v)))
        sz = jpeg_size(os.path.join(JPEG, v, frames[0]))
        if sz and sz[1] >= minh:
            out.append((v, sz, len(frames)))
    return out

for h in (720, 1080):
    cand = find_by_height(h)
    print(f"\nvideos with height >= {h}: {len(cand)}")
    for v, sz, nf in sorted(cand, key=lambda x: -x[2])[:5]:
        print(f"   {v}: {sz[0]}x{sz[1]}, {nf} frames")
