# -*- coding: utf-8 -*-
"""Label-free mirror test: bbox-normalized silhouette IoU of A vs B and vs h-flipped B.
Answers: is the guide's IMAGE mirrored relative to source / gen (Blender camera flip),
or is only MediaPipe's L/R handedness label flipped on the faceless mannequin?"""
import os, sys, numpy as np, cv2
os.environ.setdefault("GLOG_minloglevel", "3")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import motion_qc as M
import r04_shot07_qc as Q


def masks(clip):
    fg = M.foreground_masks(clip["gray"])  # (F,H,W) bool
    return fg


def norm(mask, size=128):
    ys, xs = np.where(mask)
    if ys.size < 50:
        return None
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    if y1 - y0 < 20 or x1 - x0 < 10:
        return None
    crop = mask[y0:y1 + 1, x0:x1 + 1].astype(np.uint8) * 255
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA) > 127


def iou(a, b):
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else np.nan


def test(ma, mb, tag):
    n = min(len(ma), len(mb))
    same, flip = [], []
    for f in range(n):
        a, b = norm(ma[f]), norm(mb[f])
        if a is None or b is None:
            continue
        same.append(iou(a, b))
        flip.append(iou(a, b[:, ::-1]))
    s, fl = np.array(same), np.array(flip)
    print(f"{tag}: n={s.size} same med={np.nanmedian(s):.3f}  flipped med={np.nanmedian(fl):.3f}  "
          f"flip_wins={(fl > s).mean():.3f}  diff med={np.nanmedian(fl - s):+.3f}")
    return s, fl


def main():
    lm, mp = M.make_landmarker()
    C = {k: M.load_clip(lm, mp, Q.VID[k]) for k in ("gen", "guide", "source", "gen_r11")}
    m = {k: masks(v) for k, v in C.items()}
    for k, v in m.items():
        print(f"fg fill {k}: {np.mean([x.mean() for x in v]):.4f}")
    test(m["guide"], m["source"], "guide vs source")
    test(m["gen"], m["guide"], "gen   vs guide ")
    test(m["gen"], m["source"], "gen   vs source")
    test(m["gen_r11"], m["source"], "gen11 vs source")


if __name__ == "__main__":
    main()
