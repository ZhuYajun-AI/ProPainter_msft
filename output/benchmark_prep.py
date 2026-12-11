import os
import cv2
import numpy as np

BASE = "/data/propainter_analyse_report/ProPainter_msft"
BMX = os.path.join(BASE, "inputs/object_removal/bmx-trees")
BMX_MASK = os.path.join(BASE, "inputs/object_removal/bmx-trees_mask")
RUNNING = os.path.join(BASE, "inputs/video_completion/running_car.mp4")
MASK_LOGO = os.path.join(BASE, "inputs/video_completion/mask_logo.png")

OUT = os.path.join(BASE, "output/benchmark")

def prep_folder_720p():
    dst = os.path.join(OUT, "720p_80", "frames")
    dmask = os.path.join(OUT, "720p_80", "masks")
    os.makedirs(dst, exist_ok=True)
    os.makedirs(dmask, exist_ok=True)
    names = sorted(os.listdir(BMX))
    n = len(names)
    print("720p_80 frames total:", n)
    for i, nm in enumerate(names):
        img = cv2.imread(os.path.join(BMX, nm))
        r = cv2.resize(img, (1280, 720), interpolation=cv2.INTER_LINEAR)
        cv2.imwrite(os.path.join(dst, nm), r, [cv2.IMWRITE_JPEG_QUALITY, 95])
        mname = os.path.splitext(nm)[0] + ".png"
        m = cv2.imread(os.path.join(BMX_MASK, mname))
        if m is None:
            raise FileNotFoundError(os.path.join(BMX_MASK, mname))
        m = cv2.resize(m, (1280, 720), interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(os.path.join(dmask, mname), m)
    print("720p_80 prep done")

def prep_video_1080p_50():
    dst = os.path.join(OUT, "1080p_50", "frames")
    dmask = os.path.join(OUT, "1080p_50", "masks")
    os.makedirs(dst, exist_ok=True)
    os.makedirs(dmask, exist_ok=True)
    cap = cv2.VideoCapture(RUNNING)
    count = 0
    i = 0
    while count < 50:
        ret, frame = cap.read()
        if not ret:
            break
        r = cv2.resize(frame, (1920, 1080), interpolation=cv2.INTER_LINEAR)
        cv2.imwrite(os.path.join(dst, f"{i:05d}.jpg"), r, [cv2.IMWRITE_JPEG_QUALITY, 95])
        i += 1
        count += 1
    cap.release()
    print("1080p_50 frames extracted:", i)
    m = cv2.imread(MASK_LOGO)
    m = cv2.resize(m, (1920, 1080), interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(os.path.join(dmask, "00000.jpg"), m)
    print("1080p_50 mask prep done")

prep_folder_720p()
prep_video_1080p_50()
print("ALL DONE:", OUT)
