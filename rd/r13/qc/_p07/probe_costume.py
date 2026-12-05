"""Costume / midriff-exposure probe.

The identity sheet showed w302 wearing a two-piece outfit with a bare midriff while w301 wears
the locked floor-length gown. Measure that instead of arguing about it: take the band between
the shoulder line and the hip line (the torso), and compute
  * skin fraction  — pixels whose HSV crosses a skin range (this is the "露腰" signature)
  * red-garment fraction — saturated red/orange pixels (the costume colour)
  * gold fraction  — the phoenix embroidery / crown accents
Then report the per-window median over the 6 identity frames.
"""
import sys, pathlib
import numpy as np
import cv2

RD = pathlib.Path(r"D:\AI-Design\tela-native\rd")
sys.path.insert(0, str(RD / "r13" / "qc"))
import motion_qc as M
import r04_w04_qc as Q

ROOTS = {
    "w04": RD / "r14" / "windows" / "w04",
    "wA": RD / "r14" / "windows" / "wA",
}


def skin_mask(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0].astype(np.float32) * 2.0, hsv[:, :, 1] / 255.0, hsv[:, :, 2] / 255.0
    skin = (((h <= 25) | (h >= 330)) & (s >= 0.20) & (s <= 0.75) & (v >= 0.35))
    return skin.astype(np.float32)


def colour_masks(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h = hsv[:, :, 0].astype(np.float32) * 2.0
    s = hsv[:, :, 1] / 255.0
    v = hsv[:, :, 2] / 255.0
    red = (((h <= 25) | (h >= 335)) & (s >= 0.45) & (v >= 0.20))
    gold = ((h >= 30) & (h <= 60) & (s >= 0.35) & (v >= 0.45))
    # exclude skin from the "red garment" count: skin is low-saturation red
    red = red & (s >= 0.55)
    return red.astype(np.float32), gold.astype(np.float32)


def torso_profile(clip_path, frames=(0, 24, 48, 73, 98, 123), backend="mediapipe"):
    lm_mp = M.make_landmarker()
    c = Q.load_clip_robust(lm_mp, clip_path, retry=False)
    cap = cv2.VideoCapture(str(clip_path))
    rows = []
    f = 0
    while cap.isOpened():
        ok, fr = cap.read()
        if not ok:
            break
        if f in frames:
            lms = c["lms"][f]
            if np.isfinite(lms[0, 0]):
                sh = 0.5 * (lms[M.IDX["l_sh"], :2] + lms[M.IDX["r_sh"], :2])
                hp = 0.5 * (lms[M.IDX["l_hip"], :2] + lms[M.IDX["r_hip"], :2])
                ym0, ym1 = sh[1], hp[1]
                if ym1 > ym0 + 0.02:
                    # widen slightly around the body centre so the waist is not clipped
                    cx = 0.5 * (sh[0] + hp[0])
                    half = 0.55 * abs(lms[M.IDX["l_sh"], 0] - lms[M.IDX["r_sh"], 0]) + 0.05
                    H, W = fr.shape[:2]
                    x0, x1 = int(np.clip((cx - half) * W, 0, W - 1)), int(np.clip((cx + half) * W, 1, W))
                    y0, y1 = int(np.clip(ym0 * H, 0, H - 1)), int(np.clip(ym1 * H, 1, H))
                    box = fr[y0:y1, x0:x1]
                    if box.size > 400:
                        sk = float(skin_mask(box).mean())
                        rd, gd = colour_masks(box)
                        rows.append({"frame": f, "skin": sk,
                                     "red": float(rd.mean()), "gold": float(gd.mean()),
                                     "px": int(box.shape[0] * box.shape[1])})
        f += 1
    cap.release()
    return rows


out = {}
for tag, root in ROOTS.items():
    for wdir in sorted(p for p in root.iterdir() if p.is_dir()):
        gen = next(iter(sorted(wdir.glob("tela*.mp4"))), None)
        if gen is None:
            continue
        rows = torso_profile(gen)
        if not rows:
            continue
        med = {k: round(float(np.median([r[k] for r in rows])), 3) for k in ("skin", "red", "gold")}
        out[f"{tag}/{wdir.name}"] = {"torso_median": med,
                                     "per_frame": [{k: (round(v, 3) if isinstance(v, float) else v)
                                                    for k, v in r.items()} for r in rows]}
        print(f"{tag}/{wdir.name}: skin {med['skin']:.3f}  red {med['red']:.3f}  "
              f"gold {med['gold']:.3f}  (n={len(rows)} frames)")
        print("   per-frame skin:", [r["skin"] for r in rows])

import json
p = RD / "r13" / "qc" / "r04_costume_probe.json"
p.write_text(json.dumps(out, indent=1), encoding="utf-8")
print("->", p)
