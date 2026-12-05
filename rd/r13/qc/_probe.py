# -*- coding: utf-8 -*-
"""probe: is the low source-vs-generated pose correlation real, or a pipeline artifact?
Controls
  A) pipeline self-test : source vs source downscaled to 832x480 (same content, same codec
     family, different resolution) -> must be high; proves the extractor is sensitive.
  B) unrelated-shot floor: source(shot i) vs generated(shot j!=i) -> the "different dance" floor.
  C) joint position error in torso units (continuous, more sensitive than raster IoU), real vs null.
  D) smoothed (5-frame) + velocity-domain correlation.
"""
import sys, json, subprocess, pathlib
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import motion_qc as M

RD = M.RD
lm, mp = M.make_landmarker()
rng = np.random.default_rng(M.SEED)
cache = {}


def get(path):
    key = str(path)
    if key not in cache:
        lms, gray, W, H, F, fps = M.extract_video(lm, mp, path)
        ang, pos, aok, pok = M.build_features(lms, W, H)
        cache[key] = dict(lms=lms, gray=gray, W=W, H=H, F=F, ang=ang, pos=pos,
                          aok=aok, pok=pok, v=M.valid_mask(lms),
                          e=M.smooth(M.pose_energy(ang, pos, aok, pok)[0], 3))
    return cache[key]


shots = {3: "03_job-1795761321166265", 4: "04_job-1795930581397765", 5: "05_job-1795154003846693"}
S, G = {}, {}
for i, d in shots.items():
    S[i] = get(RD / "r11/shots" / d / "source.mp4")
    G[i] = get(RD / "r11/shots" / d / "out_r11.mp4")
    print("loaded", i)

# --- A) pipeline self-test: downscale source to 832x480 (same as generated) -------------
for i, d in shots.items():
    out = M.QC / f"_selftest_shot{i:02d}_832x480.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i",
                    str(RD / "r11/shots" / d / "source.mp4"),
                    "-vf", "scale=832:480", "-c:v", "libx264", "-crf", "20",
                    "-pix_fmt", "yuv420p", str(out)], check=True)
    D = get(out)
    a = S[i]
    r_ang, sp_ang, n_ang, _, _ = M.series_corr(a["ang"], D["ang"], a["aok"], D["aok"])
    r_pos, _, n_pos, _, _ = M.series_corr(a["pos"], D["pos"], a["pok"], D["pok"])
    print(f"[selftest {i}] src vs src@832x480  ang r={r_ang:.3f} pos r={r_pos:.3f} (n~{n_ang})")

# --- C) joint position error in torso units --------------------------------------------
def joint_err(A, B):
    """mean |pA-pB| in torso units over jointly-valid landmark columns."""
    vals = []
    for c in range(A["pos"].shape[1]):
        m = A["pok"][:, c] & B["pok"][:, c] & np.isfinite(A["pos"][:, c]) & np.isfinite(B["pos"][:, c])
        if m.sum() < 20:
            continue
        # pos features are the normalized (x,y) of 16 points, 2 columns each
        vals.append(np.mean(np.abs(A["pos"][m, c] - B["pos"][m, c])))
    # -> per-axis mean; combine x/y of same joints is implicit in the mean
    return float(np.mean(vals)) if vals else float("nan")


def joint_dist(A, B):
    """mean per-joint 2D distance (torso units) over jointly-valid points."""
    F = min(A["F"], B["F"])
    ds = []
    for f in range(F):
        if not (A["v"][f] and B["v"][f]):
            continue
        pa, pb = {}, {}
        ok = True
        for j, name in enumerate(M.POS_JOINTS):
            ca, cb = 2 * j, 2 * j
            if not (A["pok"][f, ca] and B["pok"][f, cb]):
                ok = False
                break
            pa[name] = np.array([A["pos"][f, ca], A["pos"][f, ca + 1]])
            pb[name] = np.array([B["pos"][f, cb], B["pos"][f, cb + 1]])
        if ok:
            ds.append(np.mean([np.linalg.norm(pa[k] - pb[k]) for k in pa]))
    return float(np.mean(ds)) if ds else float("nan"), len(ds)


print("\n== same-shot / cross-shot ==")
for i in (3, 4, 5):
    for j in (3, 4, 5):
        a, b = S[i], G[j]
        n = min(a["F"], b["F"])
        r_ang, sp_ang, _, _, _ = M.series_corr(a["ang"][:n], b["ang"][:n], a["aok"][:n], b["aok"][:n])
        r_pos, _, _, _, _ = M.series_corr(a["pos"][:n], b["pos"][:n], a["pok"][:n], b["pok"][:n])
        # smoothed
        sa = M.fill_nan(a["ang"][:n]); sb = M.fill_nan(b["ang"][:n])
        ssa = np.array([M.smooth(sa[:, c], 5) for c in range(sa.shape[1])]).T
        ssb = np.array([M.smooth(sb[:, c], 5) for c in range(sb.shape[1])]).T
        r_sm, _, _, _, _ = M.series_corr(ssa, ssb, a["aok"][:n], b["aok"][:n])
        d, nd = joint_dist(a, b)
        tag = "SAME " if i == j else "cross"
        print(f"  {tag} src{i} vs gen{j}: ang r={r_ang:+.3f} pos r={r_pos:+.3f} "
              f"smoothed r={r_sm:+.3f} jointdist={d:.3f} (n={nd})")

print("\n== null distribution for ang r (shot3 vs gen3), block shuffle ==")
a, b = S[3], G[3]
n = min(a["F"], b["F"])
vals = []
for _ in range(60):
    idx = M.block_perm(n, 8, rng)
    r, _, _, _, _ = M.series_corr(a["ang"][:n][idx], b["ang"][:n], a["aok"][:n][idx], b["aok"][:n])
    vals.append(r)
v = np.array(vals)
print(f"  null mean={v.mean():.3f} std={v.std():.3f} p95={np.percentile(v,95):.3f} max={v.max():.3f}")

# --- D) velocity domain ----------------------------------------------------------------
print("\n== velocity-domain correlation ==")
for i in (3, 4, 5):
    a, b = S[i], G[i]
    n = min(a["F"], b["F"])
    va = np.diff(M.fill_nan(a["ang"][:n]), axis=0)
    vb = np.diff(M.fill_nan(b["ang"][:n]), axis=0)
    r, _, _, _, _ = M.series_corr(va, vb, a["aok"][:n][:-1], b["aok"][:n][:-1])
    print(f"  shot{i}: angle-velocity r={r:+.3f}")
