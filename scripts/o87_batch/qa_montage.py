#!/usr/bin/env python3
# Build labeled QA montage grids from prod_nude shots.
# Usage: py qa_montage.py s01 s02 s03 ...   (max 6 per grid)
# Extracts 3 frames (25%/50%/75%) per shot, tiles into one labeled image.
import os, subprocess, sys
from PIL import Image, ImageDraw

ROOT = r"D:\AI-Work\o87-dw\mv_nangong\prod_nude"
SHOTS = os.path.join(ROOT, "shots")
QA = os.path.join(ROOT, "qa_frames")
FFMPEG = r"D:\AI-Work\tela-wt-int\native\build\sm89\ffmpeg.exe"
FPS = 24.0
NFRAMES = 124

def extract(shot_id, idx, t):
    out = os.path.join(QA, f"{shot_id}_{idx}.png")
    subprocess.run([FFMPEG, "-y", "-ss", f"{t:.3f}", "-i",
                    os.path.join(SHOTS, shot_id + ".mp4"),
                    "-frames:v", "1", "-vf", "scale=672:384", "-update", "1", out],
                   capture_output=True, timeout=60)
    return out

def main():
    ids = sys.argv[1:]
    assert len(ids) <= 6, "max 6 shots per grid"
    os.makedirs(QA, exist_ok=True)
    strips = []
    for sid in ids:
        paths = []
        for j, frac in enumerate((0.25, 0.5, 0.75)):
            t = (NFRAMES * frac) / FPS
            paths.append(extract(sid, "abc"[j], t))
        imgs = [Image.open(p) for p in paths if os.path.exists(p)]
        if not imgs:
            print(f"{sid}: NO FRAMES")
            continue
        strip = Image.new("RGB", (672 * len(imgs), 384), (0, 0, 0))
        for k, im in enumerate(imgs):
            strip.paste(im, (672 * k, 0))
        strips.append((sid, strip))
    if not strips:
        sys.exit(1)
    W, H = strips[0][1].size
    ROWS = (len(strips) + 1) // 2
    grid = Image.new("RGB", (W * 2 + 10, (H + 26) * ROWS), (10, 10, 14))
    d = ImageDraw.Draw(grid)
    for n, (sid, strip) in enumerate(strips):
        r, c = divmod(n, 2)
        x, y = c * (W + 10), r * (H + 26)
        d.text((x + 6, y + 5), sid, fill=(255, 220, 120))
        grid.paste(strip, (x, y + 26))
    out = os.path.join(QA, "grid_" + "_".join(ids) + ".png")
    grid.save(out, quality=92)
    print(out)

if __name__ == "__main__":
    main()