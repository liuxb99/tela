"""Cross-check the window-scan 'full_body' definition against the harness 'body_in_frame'.

The scan reported full_body_rate=0.500 / body_fill=0.595 for block A t=47.0, but the
harness preflight on the same pixels (w301/clip.mp4, verified identical to source t=47.0
by MAD 0.28 / audio r 0.98) only reaches body_in_frame=0.145. Something is off by
construction, so recompute *all three* definitions frame by frame here.
"""
import sys, pathlib
import numpy as np
RD = pathlib.Path(r"D:\AI-Design\tela-native\rd")
sys.path.insert(0, str(RD / "r13" / "qc"))
import motion_qc as M

CLIP = RD / "r14" / "windows" / "wA" / "w301" / "clip.mp4"
KEY = ("l_sh", "r_sh", "l_hip", "r_hip", "l_kn", "r_kn", "l_an", "r_an")
IDX = {n: i for i, n in zip(M.NAMES, range(33))} if False else None

lm_mp, mp = M.make_landmarker()
c = M.load_clip(lm_mp, mp, CLIP)
lms = c["lms"]            # (F,33,>=3)
F = lms.shape[0]
names = None
print("clip", CLIP.name, "F", F, "W,H", c["W"], c["H"], "det(vis mean)", round(c["det"], 3))

pose_found = ~np.all(np.isnan(lms[:, :, 0]), axis=1)
inx = np.zeros((F, len(KEY)), bool)
pres = np.zeros((F, len(KEY)))
for j, n in enumerate(KEY):
    k = M.IDX[n]
    x, y = lms[:, k, 0], lms[:, k, 1]
    pr = lms[:, k, 4] if lms.shape[2] > 4 else lms[:, k, 3]
    inx[:, j] = np.isfinite(x) & np.isfinite(y) & (x >= 0) & (x <= 1) & (y >= 0) & (y <= 1)
    pres[:, j] = np.nan_to_num(pr)

full_scan_all = pose_found & inx.all(1)                      # scan: all 8 in-frame
full_scan_pres = full_scan_all & (pres > 0.3).all(1)         # scan also requires presence
body_harness = c["v"] > 0.5                                  # harness: upper 8 visibility

def bbox_h(i):
    ok = pose_found[i]
    if not ok:
        return np.nan
    ys = lms[i, :, 1]
    ys = ys[np.isfinite(ys)]
    return float(ys.max() - ys.min()) if ys.size else np.nan

bh = np.array([bbox_h(i) for i in range(F)])
print(f"pose_found            {pose_found.mean():.3f}")
print(f"all8 in-frame         {full_scan_all.mean():.3f}")
print(f"all8 in-frame+pres>.3 {full_scan_pres.mean():.3f}")
print(f"harness body_in_frame(c.v) {c['v'].mean():.3f}  (this is the 'det' shown as 0.38)")
print(f"bbox_h median {np.nanmedian(bh):.3f} (frac of frame height)  p10 {np.nanpercentile(bh,10):.3f}")

# where are the frames that the scan would count but the harness would not?
mism = full_scan_all & ~body_harness
print("frames counted by scan but not harness:", int(mism.sum()))
print("ankle/knee visibility on those frames (mean):",
      np.round(np.nanmean(c["v"][mism][:, [M.IDX[k] for k in ("l_kn", "r_kn", "l_an", "r_an")]]), 3)
      if mism.any() else None)
print("first 12 frames det vis:", np.round(c["v"][:12], 2))


