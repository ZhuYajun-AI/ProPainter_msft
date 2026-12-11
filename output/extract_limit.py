import os
import re

base = "/data/propainter_analyse_report/ProPainter_msft/output"
tests = ["1080p_60", "1080p_70", "1080p_80", "1440p_30", "1440p_50", "4K_10", "4K_20"]
for t in tests:
    f = os.path.join(base, f"limit_npu_smi_{t}.log")
    peak = 0
    if os.path.exists(f):
        txt = open(f, errors="replace").read()
        # HBM usage lines look like "... 12345  / 98304" ; take max of the first card block occurrences
        for m in re.findall(r"(\d+)\s+/\s+98304", txt):
            v = int(m)
            if v > peak:
                peak = v
    print(f"{t}: peak_HBM={peak} MB ({peak/98304*100:.1f}%)")

print("=== error stage ===")
for t in tests:
    lf = os.path.join(base, f"limit_infer_{t}.log")
    if not os.path.exists(lf):
        continue
    txt = open(lf, errors="replace").read()
    oom = "OutOfMemory" in txt or "out of memory" in txt.lower()
    # which file/line in stack
    hits = re.findall(r"File \"([^\"]+\.py)\", line (\d+)", txt)
    loc = hits[-1] if hits else ("-", "-")
    tried = re.search(r"Tried to allocate ([\d.]+ GiB)", txt)
    print(f"{t}: OOM={oom} loc={os.path.basename(loc[0])}:{loc[1]} tried={tried.group(1) if tried else '-'}")
