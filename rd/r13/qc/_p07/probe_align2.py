# -*- coding: utf-8 -*-
"""Probe 2: is the L/R swap a consistent global convention? And what is the null under swap?"""
import os, sys, numpy as np
os.environ.setdefault("GLOG_minloglevel", "3")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import motion_qc as M
import r04_shot07_qc as Q
from probe_align import J, SWAP_IDX, posmat

FPS, BLK, NN, SEED = 24, 8, 40, 1234


def frame_errs(A, B, joints, swapB=False):
    F = min(A["F"], B["F"])
    out = []
    for f in range(F):
        pa = posmat(A, f, J)
        pb = posmat(B, f, SWAP_IDX if swapB else J)
        m = np.isfinite(pa).all(1) & np.isfinite(pb).all(1)
        out.append(float(np.mean(np.linalg.norm(pa[m] - pb[m], axis=1))) if m.sum() >= 4 else np.nan)
    return np.array(out)


def main():
    lm, mp = M.make_landmarker()
    C = {k: M.load_clip(lm, mp, Q.VID[k]) for k in ("gen", "guide", "source")}
    e_raw = frame_errs(C["gen"], C["guide"], J, False)
    e_swp = frame_errs(C["gen"], C["guide"], J, True)
    ok = np.isfinite(e_raw) & np.isfinite(e_swp)
    better = (e_swp < e_raw) & ok
    print(f"frames={ok.sum()}  swap_better={better.sum()} ({better.mean():.3f})")
    print(f"raw  med={np.nanmedian(e_raw):.4f}  swap med={np.nanmedian(e_swp):.4f}")
    # temporal consistency of the choice
    idx = np.where(ok)[0]
    flips = int(np.sum(np.diff(better[idx].astype(int)) != 0))
    print(f"swap-choice flips between consecutive valid frames: {flips} / {len(idx)-1}")
    # per-frame min (cherry-pick upper bound)
    emin = np.where(ok, np.minimum(e_raw, e_swp), np.nan)
    print(f"per-frame min med={np.nanmedian(emin):.4f} p95={np.nanpercentile(emin,95):.4f}")
    # NULL under swap: shuffle guide frames with block perm
    rng = np.random.default_rng(SEED)
    n = min(C["gen"]["F"], C["guide"]["F"])
    meds, p95s = [], []
    for i in range(NN):
        idxp = M.block_perm(n, BLK, rng)
        gs = {k: (v[idxp] if k in ("pos", "pok", "ang", "aok", "v") else v)
              for k, v in C["guide"].items()}
        gs["F"] = n
        en = frame_errs(C["gen"], gs, J, True)
        meds.append(float(np.nanmedian(en)))
        p95s.append(float(np.nanpercentile(en, 95)))
    meds = np.array(meds); p95s = np.array(p95s)
    real = float(np.nanmedian(e_swp)); realp = float(np.nanpercentile(e_swp, 95))
    z = (real - meds.mean()) / (meds.std() + 1e-12)
    print(f"\nNULL(block {BLK}f, {NN}x, swap): med mean={meds.mean():.4f} std={meds.std():.4f} "
          f"min={meds.min():.4f} p5={np.percentile(meds,5):.4f} max={meds.max():.4f}")
    print(f"REAL med={real:.4f} -> z={z:.2f}  p_perm={(meds <= real).sum()/len(meds):.4f}")
    print(f"REAL p95={realp:.4f}  null p95-of-p95={np.percentile(p95s,50):.4f}")
    # uniform random permutation null too
    rng2 = np.random.default_rng(SEED + 7)
    umeds = []
    for i in range(NN):
        idxp = rng2.permutation(n)
        gs = {k: (v[idxp] if k in ("pos", "pok", "ang", "aok", "v") else v)
              for k, v in C["guide"].items()}
        gs["F"] = n
        umeds.append(float(np.nanmedian(frame_errs(C["gen"], gs, J, True))))
    umeds = np.array(umeds)
    print(f"NULL(uniform perm): med mean={umeds.mean():.4f} std={umeds.std():.4f} min={umeds.min():.4f}")
    # time-reversed guide
    rs = {k: (v[::-1].copy() if k in ("pos", "pok", "ang", "aok", "v") else v) for k, v in C["guide"].items()}
    print(f"REVERSED guide med={np.nanmedian(frame_errs(C['gen'], rs, J, True)):.4f}")
    # also raw (no swap) null to see how bad the old metric was
    rmeds = []
    rng3 = np.random.default_rng(SEED + 11)
    for i in range(NN):
        idxp = M.block_perm(n, BLK, rng3)
        gs = {k: (v[idxp] if k in ("pos", "pok", "ang", "aok", "v") else v)
              for k, v in C["guide"].items()}
        gs["F"] = n
        rmeds.append(float(np.nanmedian(frame_errs(C["gen"], gs, J, False))))
    print(f"NULL(raw, no swap): med mean={np.mean(rmeds):.4f} std={np.std(rmeds):.4f}")


if __name__ == "__main__":
    main()
