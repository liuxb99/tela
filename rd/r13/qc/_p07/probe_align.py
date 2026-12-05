# -*- coding: utf-8 -*-
"""Diagnose the joint-error offset: L/R swap vs camera-azimuth rotation vs reflection."""
import os, sys, numpy as np
os.environ.setdefault("GLOG_minloglevel", "3")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import motion_qc as M
import r04_shot07_qc as Q

J = Q.UPPER_IDX
NAMES = [M.POS_JOINTS[j] for j in J]


def other(n):
    if n.startswith("l_"):
        return "r_" + n[2:]
    if n.startswith("r_"):
        return "l_" + n[2:]
    return n


SWAP_IDX = [J[NAMES.index(other(n))] for n in NAMES]


def posmat(clip, f, joints):
    p, pk = clip["pos"][f], clip["pok"][f]
    out = np.full((len(joints), 2), np.nan)
    for i, j in enumerate(joints):
        c = 2 * j
        if pk[c] and pk[c + 1]:
            out[i] = p[c], p[c + 1]
    return out


def rigid(A, B):
    """2D rigid (rot+scale already unit via torso norm) align B->A. returns (e_nf, e_f, angle_deg)."""
    m = np.isfinite(A).all(1) & np.isfinite(B).all(1)
    if m.sum() < 4:
        return np.nan, np.nan, np.nan
    a, b = A[m], B[m]
    a = a - a.mean(0)
    b = b - b.mean(0)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return np.nan, np.nan, np.nan
    a, b = a / na, b / nb
    U, S, Vt = np.linalg.svd(b.T @ a)
    Rnf = Vt.T @ np.diag([1.0, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
    Rf = Vt.T @ np.diag([1.0, -1.0]) @ U.T
    A_, B_ = a * na, b * na
    e_nf = float(np.mean(np.linalg.norm(A_ - B_ @ Rnf.T, axis=1)))
    e_f = float(np.mean(np.linalg.norm(A_ - B_ @ Rf.T, axis=1)))
    ang = float(np.degrees(np.arctan2(Rnf[1, 0], Rnf[0, 0])))
    return e_nf, e_f, ang


def pair(clips, a, b):
    A, B = clips[a], clips[b]
    F = min(A["F"], B["F"])
    raw, en, ef, angs, sw = [], [], [], [], []
    for f in range(F):
        pa, pb = posmat(A, f, J), posmat(B, f, J)
        m = np.isfinite(pa).all(1) & np.isfinite(pb).all(1)
        if m.sum() < 4:
            continue
        raw.append(float(np.mean(np.linalg.norm(pa[m] - pb[m], axis=1))))
        e1, e2, an = rigid(pa, pb)
        en.append(e1); ef.append(e2); angs.append(an)
        pb_s = posmat(B, f, SWAP_IDX)
        sw.append(float(np.mean(np.linalg.norm(pa[m] - pb_s[m], axis=1))))
    r = lambda x: (round(float(np.nanmedian(x)), 4), round(float(np.nanpercentile(x, 95)), 4))
    print(f"\n{a} vs {b}  (F={len(raw)})")
    print(f"  raw       med/p95 = {r(raw)}")
    print(f"  rigid     med/p95 = {r(en)}")
    print(f"  reflect   med/p95 = {r(ef)}")
    print(f"  lr-swap   med/p95 = {r(sw)}")
    print(f"  angle     med={np.nanmedian(angs):.1f}°  p10/p90={np.nanpercentile(angs,10):.1f}/{np.nanpercentile(angs,90):.1f}")
    pa, pb = posmat(A, 0, J), posmat(B, 0, J)
    print("  f0 A:", np.round(pa, 2).tolist())
    print("  f0 B:", np.round(pb, 2).tolist())


def main():
    lm, mp = M.make_landmarker()
    clips = {k: M.load_clip(lm, mp, Q.VID[k]) for k in ("gen", "guide", "source", "gen_r11")}
    print("NAMES:", NAMES)
    print("SWAP_IDX:", [M.POS_JOINTS[j] for j in SWAP_IDX])
    for a, b in (("gen", "guide"), ("gen_r11", "guide"), ("guide", "source"), ("gen", "source")):
        pair(clips, a, b)


if __name__ == "__main__":
    main()
