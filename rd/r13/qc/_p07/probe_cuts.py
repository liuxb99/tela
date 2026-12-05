"""Recount scene transitions with ffmpeg's scene score for the windows r03_window_scan.py ranked.

Why: the scan's cut detector (gray 32-bin histogram L1/2 >= 0.45) reported cut_count=0 for
block A t=47.0, but the produced w301/clip.mp4 clearly changes shot inside the window
(face close-up -> feet -> cloth -> wide). ffmpeg scene scores there are 0.26-0.39, i.e. below
the hist threshold, so the scan UNDER-COUNTS cuts. This probe recomputes a consistent
count for every candidate window so the ranking can be checked.
"""
import json, pathlib, re, subprocess
import numpy as np

RD = pathlib.Path(r"D:\AI-Design\tela-native\rd")
FFMPEG = r"C:\msys64\ucrt64\bin\ffmpeg.exe"
SCAN = RD / "r13" / "qc" / "r03_window_scan.json"
BLOCK_FILES = {b: RD / "r13" / "qc" / "_p07" / "scan" / f"block{b}.mp4" for b in "ABC"}
WIN = 124 / 24.0

scan = json.loads(SCAN.read_text(encoding="utf-8"))
blocks = {b: (v["t0"], v["t1"]) for b, v in scan["blocks"].items()}

events = {}
for b, path in BLOCK_FILES.items():
    if not path.is_file():
        print("missing", path)
        continue
    out = subprocess.run([FFMPEG, "-hide_banner", "-nostats", "-i", str(path),
                          "-vf", "select='gt(scene,0.20)',metadata=print", "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    ts = [float(m) for m in re.findall(r"pts_time:\s*([0-9.]+)", out)]
    events[b] = sorted(ts)
    print(f"block {b} t0={blocks[b][0]} scene>=0.20 events: {[round(x,3) for x in ts]}")

# candidate windows straight out of the scan
cands = []
for key in ("best_triplets", "best_triplets_by_score"):
    for t in scan.get(key, []):
        cands.append((key, t["block"], tuple(t["t"]), t.get("cut_total")))
for w in scan.get("best_single_windows", []):
    cands.append(("best_single", w["block"], (w["t"],), w.get("cut_count")))

printed = set()
for key, b, ts, old in cands:
    if (key, b, ts) in printed:
        continue
    printed.add((key, b, ts))
    t0 = blocks[b][0]
    per = []
    for t in ts:
        rel0, rel1 = t - t0, t - t0 + WIN
        n = sum(1 for e in events.get(b, []) if rel0 <= e < rel1)
        per.append(n)
    print(f"{key:22s} {b} t={ts}  ffmpeg_cuts={per} total={sum(per)}  (scan hist threshold said {old})")
