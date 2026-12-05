"""Waist-band probe: is the midriff covered?

Everything else was noisy (skin masks overlap the deep-red gown under warm stage light). What
is robust is the *centre of the waist band*: on the locked floor-length gown it is red fabric;
on a two-piece outfit it is bare skin. Take the torso box (shoulder line -> hip line, widened
around the body centre), look at the middle 40 % of its width and the 45-70 % height band, and
report the fraction of "red fabric" vs "skin-like" pixels there.

Red fabric: HSV hue within +-25 deg of red AND saturation >= 0.70 (the gown is a deep saturated
red; skin under the same light sits at saturation 0.25-0.55).
Skin-like: hue within +-20 deg of 25 deg (orange) AND 0.20 <= saturation <= 0.60 AND value >= 0.35.
"""
import sys, pathlib, json
import numpy as np
import cv2

RD = pathlib.Path(r"D:\AI-Design\tela-native\rd")
sys.path.insert(0, str(RD / "r13" / "qc"))
import motion_qc as M
import r04_w04_qc as Q

FRAMES = (0, 24, 48, 73, 98, 123)


def bands(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h = hsv[:, :, 0].astype(np.float32) * 2.0
    s = hsv[:, :, 1].astype(np.float32) / 255.0
    v = hsv[:, :, 2].astype(np.float32) / 255.0
    red = ((h <= 25) | (h >= 335)) & (s >= 0.70) & (v >= 0.15)
    skin = (h >= 5) & (h <= 45) & (s >= 0.20) & (s <= 0.60) & (v >= 0.35)
    return red, skin


def profile(path):
    lm_mp = M.make_landmarker()
    c = Q.load_clip_robust(lm_mp, path, retry=False)
    cap = cv2.VideoCapture(str(path))
    rows = []
    f = 0
    while cap.isOpened():
        ok, fr = cap.read()
        if not ok:
            break
        if f in FRAMES:
            lms = c["lms"][f]
            if np.isfinite(lms[0, 0]):
                sh = 0.5 * (lms[M.IDX["l_sh"], :2] + lms[M.IDX["r_sh"], :2])
                hp = 0.5 * (lms[M.IDX["l_hip"], :2] + lms[M.IDX["r_hip"], :2])
                cx = 0.5 * (sh[0] + hp[0])
                sw = abs(lms[M.IDX["l_sh"], 0] - lms[M.IDX["r_sh"], 0])
                H, W = fr.shape[:2]
                half = 0.50 * sw + 0.04
                x0, x1 = int(np.clip((cx - half) * W, 0, W - 1)), int(np.clip((cx + half) * W, 1, W))
                y0, y1 = int(np.clip(sh[1] * H, 0, H - 1)), int(np.clip(hp[1] * H, 1, H))
                box = fr[y0:y1, x0:x1]
                if box.size > 900:
                    hh, ww = box.shape[:2]
                    # middle 40 % of width, 45-70 % of height = the waist band
                    sub = box[int(0.45 * hh):int(0.70 * hh),
                              int(0.30 * ww):int(0.70 * ww)]
                    rd, sk = bands(sub)
                    rows.append({"frame": f,
                                 "waist_red": round(float(rd.mean()), 3),
                                 "waist_skin": round(float(sk.mean()), 3),
                                 "torso_px": int(box.shape[0] * box.shape[1])})
        f += 1
    cap.release()
    return rows


res = {}
for root_name, root in (("w04", RD / "r14" / "windows" / "w04"),
                        ("wA", RD / "r14" / "windows" / "wA")):
    for wdir in sorted(p for p in root.iterdir() if p.is_dir()):
        gens = sorted(wdir.glob("tela*.mp4"))
        if not gens:
            continue
        rows = profile(gens[0])
        if not rows:
            print(f"{root_name}/{wdir.name}: no measurable frames")
            continue
        red = round(float(np.median([r["waist_red"] for r in rows])), 3)
        skin = round(float(np.median([r["waist_skin"] for r in rows])), 3)
        res[f"{root_name}/{wdir.name}"] = {"waist_red_median": red, "waist_skin_median": skin,
                                           "per_frame": rows}
        print(f"{root_name}/{wdir.name}: waist red {red:.3f}  waist skin {skin:.3f}  n={len(rows)}")
        print("    red per frame :", [r["waist_red"] for r in rows])
        print("    skin per frame:", [r["waist_skin"] for r in rows])

p = RD / "r13" / "qc" / "r04_costume_waist.json"
p.write_text(json.dumps(res, indent=1), encoding="utf-8")
print("->", p)
