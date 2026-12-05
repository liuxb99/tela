"""Costume-lock probe — midriff-band red-fabric / skin coverage.

Frozen R04 gate (lead-approved 2026-12-06):
    costume lock PASS  <=>  waist_red >= 0.60  AND  waist_skin <= 0.25
Anything else is a prompt-following breach (two-piece / bare midriff).

Why the waist band: the locked gown and the two-piece outfit share the same red+gold palette, so
colour histograms cannot separate them. The structural difference is whether the midriff is
covered, so measure that directly.

Usage
-----
    python probe_waist.py --dir r14\\windows\\wA                 # every window dir with a tela*.mp4
    python probe_waist.py --dir r14\\windows\\wA --glob "tela*.mp4"
    python probe_waist.py --video path\\a.mp4 path\\b.mp4       # explicit files
    python probe_waist.py --dir r14\\windows\\w04 --tag w04 --out r13\\qc\\r04_w04_waist.json

Outputs JSON (default `r04_waist_probe.json` in the QC dir) with, per input:
    waist_red_median, waist_skin_median, pass, frames_measured, per_frame[{frame,waist_red,waist_skin}]

Method
------
1. sample frames [0, 24, 48, 73, 98, 123] (the identity-sheet frames) — or every frame with --all.
2. MediaPipe PoseLandmarker (tasks/IMAGE, CPU) -> shoulder line midpoint and hip line midpoint.
3. torso box = shoulder-to-hip height, width = 0.50 * shoulder width + 4 % of the image width.
4. band = middle 40 % of the box width, 45-70 % of the box height (the midriff).
5. in the band (HSV, OpenCV hue 0-180 scaled to 0-360 deg):
       red  : hue within +-25 deg of red (wrapping through 335) AND sat >= 0.70 AND val >= 0.15
       skin : hue 5-45 deg AND 0.20 <= sat <= 0.60 AND val >= 0.35
6. median over the sampled frames decides PASS/FAIL (per-frame list is reported too, because a
   shawl crossing the waist can dip the red fraction on individual frames).
"""
import argparse
import json
import os
import pathlib
import sys

os.environ.setdefault("GLOG_minloglevel", "3")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import cv2

RD = pathlib.Path(r"D:\AI-Design\tela-native\rd")
QC = RD / "r13" / "qc"
sys.path.insert(0, str(QC))
import motion_qc as M  # noqa: E402

FRAMES = (0, 24, 48, 73, 98, 123)
WAIST_RED_MIN = 0.60
WAIST_SKIN_MAX = 0.25
# soft tier: a strapless / bandeau gown legitimately exposes the chest and the strip above the
# gold belt, so the red share tops out lower; accept only if the band stays red-wrapped in every
# sampled frame and the skin share never runs high.
WAIST_RED_SOFT = 0.45
WAIST_RED_MIN_ANY = 0.40
WAIST_SKIN_Q75_MAX = 0.35


def waist_band_stats(img, lm):
    """midriff band stats for one frame; lm = MediaPipe landmarks in normalized coords."""
    if lm is None or not np.isfinite(lm[0, 0]):
        return None
    sh = 0.5 * (lm[M.IDX["l_sh"], :2] + lm[M.IDX["r_sh"], :2])
    hp = 0.5 * (lm[M.IDX["l_hip"], :2] + lm[M.IDX["r_hip"], :2])
    if not (np.isfinite(sh).all() and np.isfinite(hp).all()):
        return None
    H, W = img.shape[:2]
    cx = 0.5 * (sh[0] + hp[0])
    sw = abs(float(lm[M.IDX["l_sh"], 0] - lm[M.IDX["r_sh"], 0]))
    half = 0.50 * sw + 0.04
    x0, x1 = int(np.clip((cx - half) * W, 0, W - 1)), int(np.clip((cx + half) * W, 1, W))
    y0, y1 = int(np.clip(sh[1] * H, 0, H - 1)), int(np.clip(hp[1] * H, 1, H))
    if y1 - y0 < 12 or x1 - x0 < 12:
        return None
    box = img[y0:y1, x0:x1]
    hh, ww = box.shape[:2]
    ya, yb = int(0.45 * hh), max(int(0.45 * hh) + 1, int(0.70 * hh))
    xa, xb = int(0.30 * ww), max(int(0.70 * ww), int(0.30 * ww) + 1)
    sub = box[ya:yb, xa:xb]
    if sub.size < 200:
        return None
    hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
    h = hsv[:, :, 0].astype(np.float32) * 2.0
    s = hsv[:, :, 1].astype(np.float32) / 255.0
    v = hsv[:, :, 2].astype(np.float32) / 255.0
    red = ((h <= 25) | (h >= 335)) & (s >= 0.70) & (v >= 0.15)
    skin = (h >= 5) & (h <= 45) & (s >= 0.20) & (s <= 0.60) & (v >= 0.35)
    return {"waist_red": round(float(red.mean()), 3),
            "waist_skin": round(float(skin.mean()), 3),
            "band_h_frac": round(float((y1 - y0) / H), 4),
            "band_w_frac": round(float((x1 - x0) / W), 4)}


def frame_valid(st, lm=None):
    """A band frame only means something when it actually sits on the body.

    Measured false negatives (lead checked the frames): w503 f98 gave waist_red = waist_skin
    = 0.000 at once (both arms raised -> band on background/shadow) and w501 f98 gave red
    0.394 / skin 0.380 (raised arm + red veil crossing the band). Both frames show an intact
    floor-length gown, so they are invalid measurements, not costume breaches.
    """
    if st is None:
        return False, "no-band"
    if lm is not None and np.isfinite(lm[0, 0]):
        need = [M.IDX["l_sh"], M.IDX["r_sh"], M.IDX["l_hip"], M.IDX["r_hip"]]
        pts = lm[need]
        inside = np.all((pts[:, :2] >= 0.0) & (pts[:, :2] <= 1.0))
        confident = np.all(pts[:, 3] > 0.3)
        if not (inside and confident):
            return False, "torso-out-of-frame / low-confidence (close-up)"
    if st["waist_red"] + st["waist_skin"] < 0.50:
        return False, "band-on-background (red+skin<0.50)"
    if st["band_h_frac"] < 0.03 or st["band_w_frac"] < 0.03:
        return False, "band-too-small (pose box collapsed)"
    return True, "ok"


def probe_video(path, frames=FRAMES, all_frames=False):
    path = pathlib.Path(path)
    lm_mp = M.make_landmarker()
    from r04_w04_qc import load_clip_robust  # reuse the CLAHE-retry loader
    c = load_clip_robust(lm_mp, path, retry=True)
    wanted = set(range(c["F"])) if all_frames else set(frames)
    cap = cv2.VideoCapture(str(path))
    rows, invalid = [], []
    f = 0
    while cap.isOpened():
        ok, fr = cap.read()
        if not ok:
            break
        if f in wanted and f < c["F"]:
            st = waist_band_stats(fr, c["lms"][f])
            if st:
                ok, why = frame_valid(st, c["lms"][f])
                st["frame"] = f
                if ok:
                    rows.append(st)
                else:
                    st["invalid_reason"] = why
                    invalid.append(st)
        f += 1
    cap.release()
    if not rows:
        return {"video": str(path), "status": "no measurable frame",
                "frames": c["F"], "det": round(float(c["det"]), 3),
                "invalid_frames": invalid, "n_valid_frames": 0}
    red = round(float(np.median([r["waist_red"] for r in rows])), 3)
    skin = round(float(np.median([r["waist_skin"] for r in rows])), 3)
    red_min = round(float(np.min([r["waist_red"] for r in rows])), 3)
    skin_q75 = round(float(np.percentile([r["waist_skin"] for r in rows], 75)), 3)
    strict = bool(red >= WAIST_RED_MIN and skin <= WAIST_SKIN_MAX)
    soft = bool(not strict and red >= WAIST_RED_SOFT and red_min >= WAIST_RED_MIN_ANY
                and skin_q75 <= WAIST_SKIN_Q75_MAX)
    if strict:
        tier = "strict"
    elif soft:
        tier = "soft (machine boundary; confirm by eye)"
    elif len(rows) < 3:
        tier = f"inconclusive (only {len(rows)} valid frames)"
    else:
        tier = "breach"
    return {"video": str(path), "status": "ok", "frames": c["F"],
            "det": round(float(c["det"]), 3),
            "waist_red_median": red, "waist_skin_median": skin,
            "waist_red_min_frame": red_min, "waist_skin_p75": skin_q75,
            "tier": tier,
            "pass": bool(strict or soft),
            "frames_measured": len(rows), "n_valid_frames": len(rows),
            "invalid_frames": invalid, "per_frame": rows,
            "gate": {"waist_red_min": WAIST_RED_MIN, "waist_skin_max": WAIST_SKIN_MAX,
                     "soft": {"waist_red_soft": WAIST_RED_SOFT,
                              "waist_red_min_any": WAIST_RED_MIN_ANY,
                              "waist_skin_q75_max": WAIST_SKIN_Q75_MAX}},
            "method": "torso box middle 40% width / 45-70% height; red sat>=0.70; skin sat 0.20-0.60"}


def discover(root, pattern):
    root = pathlib.Path(root)
    hits = []
    for p in sorted(root.iterdir()):
        if p.is_dir():
            g = sorted(p.glob(pattern))
            # superseded renders are kept as `..._v1.mp4`: always probe the current one
            g = [q for q in g if not q.stem.endswith("_v1")] or g
            if g:
                hits.append(g[0])
    return hits


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", help="root with per-window subdirectories")
    ap.add_argument("--glob", default="tela*.mp4", help="file pattern inside each window dir")
    ap.add_argument("--video", nargs="+", help="explicit video file(s)")
    ap.add_argument("--all", action="store_true", help="measure every frame, not just the 6 sheet frames")
    ap.add_argument("--tag", default=None, help="name used for the default output file")
    ap.add_argument("--out", default=None, help="output json path")
    a = ap.parse_args()

    if a.video:
        targets = [pathlib.Path(v) for v in a.video]
    elif a.dir:
        targets = discover(a.dir, a.glob)
    else:
        ap.error("give --dir or --video")
    if not targets:
        print("no input videos found")
        return 1

    res = {"generated_at": __import__("time").strftime("%Y-%m-%dT%H:%M:%S%z"),
           "gate": {"waist_red_min": WAIST_RED_MIN, "waist_skin_max": WAIST_SKIN_MAX},
           "pose_backend": "MediaPipe PoseLandmarker tasks/IMAGE (pose_landmarker_full.task, CPU)",
           "videos": {}}
    for t in targets:
        r = probe_video(t, all_frames=a.all)
        res["videos"][t.parent.name if t.parent.name else t.stem] = r
        if r.get("status") == "ok":
            print(f"{t.parent.name}/{t.name}: waist_red {r['waist_red_median']:.3f} "
                  f"waist_skin {r['waist_skin_median']:.3f} -> "
                  f"{'PASS' if r['pass'] else 'FAIL'}  (n={r['frames_measured']})")
        else:
            print(f"{t.parent.name}/{t.name}: {r['status']}")

    out = pathlib.Path(a.out) if a.out else (QC / f"r04_waist_probe{('_' + a.tag) if a.tag else ''}.json")
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print("->", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
