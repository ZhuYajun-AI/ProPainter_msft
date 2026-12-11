import os
import cv2
import numpy as np

SRC = "/data/propainter_analyse_report/ProPainter_msft/output/benchmark_valid_src/9a38b8e463"
OUT = "/data/propainter_analyse_report/ProPainter_msft/output/benchmark_limit"

jpeg_dir = os.path.join(SRC, "jpeg")
ann_dir = os.path.join(SRC, "ann")
jpeg = sorted(f for f in os.listdir(jpeg_dir) if f.lower().endswith(".jpg"))
n = len(jpeg)
objs = [d for d in os.listdir(ann_dir) if os.path.isdir(os.path.join(ann_dir, d))]
print(f"source frames: {n}, objects: {objs}")

# preload original frames + merged masks
frames_src = [cv2.imread(os.path.join(jpeg_dir, f)) for f in jpeg]
mask_src = {}
for i in range(n):
    stem = os.path.splitext(jpeg[i])[0]
    merged = None
    for o in objs:
        p = os.path.join(ann_dir, o, stem + ".png")
        if os.path.exists(p):
            m = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if m is None:
                continue
            merged = m if merged is None else cv2.bitwise_or(merged, m)
    mask_src[stem] = merged


def build(width, height, target_frames, out_name):
    fout = os.path.join(OUT, out_name, "frames")
    mout = os.path.join(OUT, out_name, "masks")
    os.makedirs(fout, exist_ok=True)
    os.makedirs(mout, exist_ok=True)
    for i in range(target_frames):
        src_idx = i % n
        img = frames_src[src_idx]
        img = cv2.resize(img, (width, height), interpolation=cv2.INTER_LINEAR)
        cv2.imwrite(os.path.join(fout, f"{i:05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        stem = os.path.splitext(jpeg[src_idx])[0]
        m = mask_src.get(stem)
        if m is None:
            m = np.zeros((height, width), dtype=np.uint8)
        m = cv2.resize(m, (width, height), interpolation=cv2.INTER_NEAREST)
        m = (m > 0).astype(np.uint8) * 255
        cv2.imwrite(os.path.join(mout, f"{i:05d}.png"), m)
    print(f"built {out_name}: {width}x{height}, {target_frames} frames")


combos = [
    (1920, 1080, 60, "1080p_60"),
    (1920, 1080, 70, "1080p_70"),
    (1920, 1080, 80, "1080p_80"),
    (2560, 1440, 30, "1440p_30"),
    (2560, 1440, 50, "1440p_50"),
    (3840, 2160, 10, "4K_10"),
    (3840, 2160, 20, "4K_20"),
]
for w, h, f, name in combos:
    build(w, h, f, name)
print("ALL DONE:", OUT)
