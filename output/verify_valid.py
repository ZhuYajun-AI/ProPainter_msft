import cv2
import os

for d in ["720p_80", "1080p_50"]:
    base = "/data/propainter_analyse_report/ProPainter_msft/output/benchmark_valid/" + d
    fr = sorted(os.listdir(base + "/frames"))
    ms = sorted(os.listdir(base + "/masks"))
    img = cv2.imread(base + "/frames/" + fr[0])
    m = cv2.imread(base + "/masks/" + ms[0], 0)
    nz = int((m > 0).sum())
    print(d, "frames=", len(fr), "masks=", len(ms),
          "size=", img.shape[1], "x", img.shape[0], "mask_nonzero_px=", nz)
    # verify frame/mask names match
    ok = all(a.split(".")[0] == b.split(".")[0] for a, b in zip(fr, ms))
    print("  name match:", ok)
