# -*- coding: utf-8 -*-
"""probe2: (1) why shot5 is NaN, (2) global time-offset search +-40 frames,
(3) upper-body-only joint distance (torso units) real vs null vs cross-shot,
(4) skeleton overlay frames to verify landmark accuracy visually."""
import sys, pathlib, subprocess
import numpy as np, cv2
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import motion_qc as M

RD = M.RD
lm, mp = M.make_landmarker()
rng = np.random.default_rng(M.SEED)
shots = {3: "03_job-1795761321166265", 4: "04_job-1795930581397765", 5: "05_job-1795154003846693"}

cache = {}
def get(p):
    k = str(p)
    if k not in cache:
        lms, gray, W, H, F, fps = M.extract_video(lm, mp, p)
        ang, pos, aok, pok = M.build_features(lms, W, H)
        cache[k] = dict(lms=lms, gray=gray, W=W, H=H, F=F, ang=ang, pos=pos,
                        aok=aok, pok=pok, v=M.valid_mask(lms))
    return cache[k]

S, G = {}, {}
for i, d in shots.items():
    S[i] = get(RD/"r11/shots"/d/"source.mp4")
    G[i] = get(RD/"r11/shots"/d/"out_r11.mp4")

print("== coverage ==")
for i in shots:
    a, b = S[i], G[i]
    print(f" shot{i} src F={a['F']} v={a['v'].mean():.2f} angok={a['aok'].mean(axis=0).mean():.2f} "
          f"pok={a['pok'].mean(axis=0).mean():.2f} | gen F={b['F']} v={b['v'].mean():.2f} "
          f"angok={b['aok'].mean(axis=0).mean():.2f} pok={b['pok'].mean(axis=0).mean():.2f}")
    per = []
    for c in range(16):
        m = a['aok'][:, c] & b['aok'][:, c]
        per.append(int(m.sum()))
    print("   per-feature joint-valid frames:", per)

# ---- (2) global lag search on aggregate z-scored angle signal -------------------------
print("\n== global time-offset search (aggregate angle signal, +-40 frames) ==")
for i in shots:
    a, b = S[i], G[i]
    n = min(a['F'], b['F'])
    A = M.fill_nan(a['ang'][:n]); B = M.fill_nan(b['ang'][:n])
    mk = a['aok'][:n].mean(axis=1) > 0.5
    mk2 = b['aok'][:n].mean(axis=1) > 0.5
    aggA = np.array([M.zscore(A[:, c]) if np.std(A[:, c]) > 1e-9 else np.zeros(n) for c in range(16)]).T
    aggB = np.array([M.zscore(B[:, c]) if np.std(B[:, c]) > 1e-9 else np.zeros(n) for c in range(16)]).T
    best = (-9, 0)
    for L in range(-40, 41):
        if L >= 0:
            x, y = aggA[:n-L], aggB[L:]
        else:
            x, y = aggA[-L:], aggB[:n+L]
        r = M.pearson(x.reshape(-1), y.reshape(-1))
        if np.isfinite(r) and r > best[0]:
            best = (r, L)
    print(f" shot{i}: best r={best[0]:+.3f} at lag {best[1]:+d} frames ({best[1]*1000/24:+.0f} ms)")

# ---- (3) upper-body joint distance ----------------------------------------------------
UP = ["nose", "l_sh", "r_sh", "l_el", "r_el", "l_wr", "r_wr", "l_hip", "r_hip"]
def jdist(A, B, joints=UP):
    F = min(A['F'], B['F'])
    ds = []
    for f in range(F):
        if not (A['v'][f] and B['v'][f]):
            continue
        acc = []
        ok = True
        for name in joints:
            j = M.POS_JOINTS.index(name)
            ca = 2*j
            if not (A['pok'][f, ca] and B['pok'][f, ca]):
                ok = False; break
            pa = np.array([A['pos'][f, ca], A['pos'][f, ca+1]])
            pb = np.array([B['pos'][f, ca], B['pos'][f, ca+1]])
            acc.append(np.linalg.norm(pa-pb))
        if ok and acc:
            ds.append(float(np.mean(acc)))
    return (float(np.mean(ds)) if ds else float("nan")), len(ds)

print("\n== upper-body joint distance (torso units), lower is better ==")
for i in shots:
    for j in shots:
        d, n = jdist(S[i], G[j])
        tag = "SAME " if i == j else "cross"
        print(f"  {tag} src{i} gen{j}: dist={d:.3f} n={n}")
# null: block-shuffled source
for i in shots:
    a, b = S[i], G[i]
    n = min(a['F'], b['F'])
    vals = []
    for _ in range(30):
        idx = M.block_perm(n, 8, rng)
        A = dict(F=n, v=a['v'][:n][idx], pos=a['pos'][:n][idx], pok=a['pok'][:n][idx])
        d, _ = jdist(A, b)
        if np.isfinite(d): vals.append(d)
    v = np.array(vals)
    real, _ = jdist(a, b)
    print(f"  shot{i}: real={real:.3f} null mean={v.mean():.3f}±{v.std():.3f} p5={np.percentile(v,5):.3f} "
          f"z={(real-v.mean())/v.std():+.2f}")

# ---- (4) skeleton overlay for visual verification -------------------------------------
CONN = M.SKEL
def draw(lms, f, W, H, img):
    lm_ = lms[f]
    if np.isnan(lm_[0,0]): return img
    pts = {i: (int(lm_[i,0]*W), int(lm_[i,1]*H)) for i in range(33)}
    for a,b in CONN:
        cv2.line(img, pts[a], pts[b], (0,255,0), 2, cv2.LINE_AA)
    for i in pts:
        cv2.circle(img, pts[i], 3, (0,128,255), -1)
    return img

print("\n== skeleton overlay -> r13/qc/_preview/ ==")
for i in (3,4,5):
    cap_s = cv2.VideoCapture(str(RD/"r11/shots"/shots[i]/"source.mp4"))
    cap_g = cv2.VideoCapture(str(RD/"r11/shots"/shots[i]/"out_r11.mp4"))
    tiles = []
    for fi in (10, 40, 70, 100):
        r1 = cap_s.set(1, fi); ok1, f1 = cap_s.read()
        cap_g.set(1, fi); ok2, f2 = cap_g.read()
        if not (ok1 and ok2): continue
        a = S[i]; b = G[i]
        f1 = cv2.resize(f1, (400, 240)); f2 = cv2.resize(f2, (400, 240))
        if fi < a['F']: draw(a['lms'], fi, a['W'], a['H'], f1)
        if fi < b['F']: draw(b['lms'], fi, b['W'], b['H'], f2)
        cv2.putText(f1, f"SRC f{fi}", (5,20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255), 1)
        cv2.putText(f2, f"GEN f{fi}", (5,20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255), 1)
        tiles.append(np.hstack([f1, f2]))
    cap_s.release(); cap_g.release()
    if tiles:
        out = M.QC/"_preview"/f"skeleton_shot{i:02d}.png"
        cv2.imwrite(str(out), np.vstack(tiles))
        print("  wrote", out)
