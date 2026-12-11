import os
import cv2
import numpy as np

SRC = "/data/propainter_analyse_report/ProPainter_msft/output/benchmark_valid_src"
OUT = "/data/propainter_analyse_report/ProPainter_msft/output/benchmark_valid"


def build(video, target_frames, out_name):
    jpeg_dir = os.path.join(SRC, video, "jpeg")
    ann_dir = os.path.join(SRC, video, "ann")
    fout = os.path.join(OUT, out_name, "frames")
    mout = os.path.join(OUT, out_name, "masks")
    os.makedirs(fout, exist_ok=True)
    os.makedirs(mout, exist_ok=True)

    jpeg = sorted(f for f in os.listdir(jpeg_dir) if f.lower().endswith(".jpg"))
    n = len(jpeg)
    print(f"[{video}] {out_name}: source frames={n}, target={target_frames}")

    # preload masks per source frame name
    mask_cache = {}
    objs = [d for d in os.listdir(ann_dir) if os.path.isdir(os.path.join(ann_dir, d))]
    for i in range(n):
        stem = os.path.splitext(jpeg[i])[0]  # e.g. 00125
        merged = None
        for o in objs:
            p = os.path.join(ann_dir, o, stem + ".png")
            if os.path.exists(p):
                m = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
                if m is None:
                    continue
                merged = m if merged is None else cv2.bitwise_or(merged, m)
        mask_cache[stem] = merged

    covered = sum(1 for s in mask_cache if mask_cache[s] is not None)
    print(f"  frames with annotation coverage: {covered}/{n}")

    for i in range(target_frames):
        src_idx = i % n
        stem = os.path.splitext(jpeg[src_idx])[0]
        img = cv2.imread(os.path.join(jpeg_dir, jpeg[src_idx]))
        cv2.imwrite(os.path.join(fout, f"{i:05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        m = mask_cache.get(stem)
        if m is None:
            m = np.zeros((img.shape[0], img.shape[1]), dtype=np.uint8)
        m = (m > 0).astype(np.uint8) * 255
        cv2.imwrite(os.path.join(mout, f"{i:05d}.png"), m)
    print(f"  wrote {target_frames} frames + masks")


build("0390fabe58", 80, "720p_80")
build("9a38b8e463", 50, "1080p_50")
print("ALL DONE:", OUT)
