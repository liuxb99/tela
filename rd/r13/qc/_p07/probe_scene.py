import re
import subprocess
import sys
import pathlib
import numpy as np

FF = r"C:\msys64\ucrt64\bin\ffmpeg.exe"
ROOT = pathlib.Path(r"D:\AI-Design\tela-native\rd\r14\windows")


def scene_scores(path):
    vf = "select='gte(scene,0)',metadata=print:file=-"
    p = subprocess.run([FF, "-v", "error", "-i", str(path), "-vf", vf, "-an", "-f", "null", "-"],
                       capture_output=True, text=True, encoding="utf-8", errors="ignore")
    return np.array([float(m) for m in re.findall(r"lavfi\.scene_score=([0-9.]+)", p.stdout)])


for tag in ("wA", "wB"):
    d = ROOT / tag
    if not d.is_dir():
        continue
    for win in sorted(p for p in d.iterdir() if p.is_dir()):
        clip = win / "clip.mp4"
        if not clip.is_file():
            continue
        a = scene_scores(clip)
        top = np.argsort(-a)[:8]
        print(f"{tag}/{win.name} n={a.size} max={a.max():.3f} p99={np.percentile(a, 99):.3f}")
        print("   top", [(int(i), round(float(a[i]), 3)) for i in top])
