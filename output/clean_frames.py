import os

base = "/data/propainter_analyse_report/ProPainter_msft/output/benchmark_valid/1080p_50/result/frames/"
removed = 0
for f in os.listdir(base):
    if f.endswith(".png"):
        idx = int(os.path.splitext(f)[0])
        if idx >= 50:
            os.remove(os.path.join(base, f))
            removed += 1
print("removed:", removed)
print("remaining:", len(os.listdir(base)))
