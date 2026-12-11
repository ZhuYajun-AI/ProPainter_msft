import cv2
import os

base = "/data/propainter_analyse_report/ProPainter_msft/output/benchmark_valid/1080p_50/result/frames/"
names = sorted(os.listdir(base))
print("total png:", len(names))
for f in names[:3] + names[-4:]:
    img = cv2.imread(base + f)
    print(f, img.shape if img is not None else None)
