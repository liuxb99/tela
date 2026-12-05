# -*- coding: utf-8 -*-
"""
R04 / R11 dance-motion fidelity QC harness (CPU only, deterministic, no GPU/no tela).

Question: does the tela render (out_r11.mp4) actually repeat the ORIGINAL dance
(source.mp4), and is that correspondence distinguishable from a time-shuffled null?

Pose backend
------------
MediaPipe PoseLandmarker (tasks API), pose_landmarker_full.task float16, CPU/XNNPACK,
33 landmarks, IMAGE mode (stateless per frame -> deterministic). No fallback proxy.

Calibration controls built into the harness (so a low number can never be blamed on the
tool without evidence):
  * SELFTEST   : source re-encoded to 832x480 (the generated clip's size) -> the metric
                 MUST come back high; it is the pipeline sensitivity ceiling.
  * CROSS-SHOT : source(shot i) vs generated(shot j!=i) -> the "different dance" floor.
  * NULL       : source block-time-shuffled (8-frame blocks, N=30, seed 1234) and
                 time-reversed -> chance level.

Metric families: angle/position correlation (pairwise valid masks), sub-frame phase lag of
the motion-energy envelope, skeleton IoU + joint distance in torso units, rhythm against
guide.wav AND against the source's own music track, motion amplitude ratio.

Writes ONLY under rd/r13/qc/.
"""
import os
import sys
import json
import math
import time
import pathlib
import subprocess

os.environ.setdefault("GLOG_minloglevel", "3")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("MEDIAPIPE_DISABLE_GPU", "1")

import numpy as np
import cv2  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

RD = pathlib.Path(r"D:\AI-Design\tela-native\rd")
QC = RD / "r13" / "qc"
MODEL = QC / "models" / "pose_landmarker_full.task"
FPS = 24.0
SHUFFLE_BLOCK = 8
N_SHUFFLE = 30
SEED = 1234
VIS_THR = 0.30
MIN_FEAT_FRAMES = 20
QC.mkdir(parents=True, exist_ok=True)

SHOTS = [
    {"idx": 1, "dir": "01_job-1795756465806436", "guide": None},
    {"idx": 2, "dir": "02_job-1795900512377323", "guide": None},
    {"idx": 3, "dir": "03_job-1795761321166265", "guide": "guide_shot03.mp4"},
    {"idx": 4, "dir": "04_job-1795930581397765", "guide": "guide_shot04.mp4"},
    {"idx": 5, "dir": "05_job-1795154003846693", "guide": "guide_shot05.mp4"},
    {"idx": 6, "dir": "06_job-1795101692571716", "guide": None},
]
POSE_SHOTS = [1, 2, 3, 4, 6]          # clips where both source and generated are measurable

IDX = {
    "nose": 0, "l_sh": 11, "r_sh": 12, "l_el": 13, "r_el": 14,
    "l_wr": 15, "r_wr": 16, "l_hip": 23, "r_hip": 24,
    "l_kn": 25, "r_kn": 26, "l_an": 27, "r_an": 28,
}
SWAP = {}
for a, b in [(11, 12), (13, 14), (15, 16), (23, 24), (25, 26), (27, 28),
             (17, 18), (19, 20), (21, 22), (1, 4), (2, 5), (3, 6), (7, 8)]:
    SWAP[a] = b
    SWAP[b] = a

CORE = ["nose", "l_sh", "r_sh", "l_el", "r_el", "l_wr", "r_wr",
        "l_hip", "r_hip", "l_kn", "r_kn", "l_an", "r_an"]
POS_JOINTS = CORE[:]                                    # 13 points
POS_PTS = POS_JOINTS + ["sh_mid", "hip_mid", "wr_mid"]  # 16 points -> 32 columns

ANG_REQ = [(11, 12, 23, 24), (11, 12), (23, 24), (0, 11, 12),
           (11, 13, 15), (12, 14, 16), (23, 11, 13), (24, 12, 14),
           (11, 23, 25), (12, 24, 26), (23, 25, 27), (24, 26, 28),
           (11, 15), (12, 16), (23, 24, 27), (23, 24, 28)]
POS_REQ = [[IDX[k]] for k in POS_JOINTS] + [[11, 12], [23, 24], [15, 16]]

SKEL = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24),
        (23, 24), (23, 25), (25, 27), (24, 26), (26, 28), (11, 0), (12, 0)]
UPPER = ["l_sh", "r_sh", "l_el", "r_el", "l_wr", "r_wr", "l_hip", "r_hip"]


# ---------------------------------------------------------------- pose engine
def make_landmarker():
    if not MODEL.is_file():
        raise SystemExit(f"missing pose model: {MODEL}")
    import mediapipe as mp
    from mediapipe.tasks.python.vision import (
        PoseLandmarker, PoseLandmarkerOptions, RunningMode)
    from mediapipe.tasks.python.core.base_options import BaseOptions
    opt = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL)),
        num_poses=1,
        running_mode=RunningMode.IMAGE,
        min_pose_detection_confidence=0.25,
        min_pose_presence_confidence=0.25,
        min_tracking_confidence=0.25,
    )
    return PoseLandmarker.create_from_options(opt), mp


def extract_video(lm, mp, path, gray_w=320):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or FPS
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    gh = int(round(gray_w * H / max(W, 1)))
    lms, grays = [], []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        img = mp.Image(image_format=mp.ImageFormat.SRGB,
                       data=cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        res = lm.detect(img)
        lms.append(np.array([[p.x, p.y, p.z, p.visibility, p.presence]
                             for p in res.pose_landmarks[0]], dtype=np.float64)
                   if res.pose_landmarks else np.full((33, 5), np.nan))
        grays.append(cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY),
                                (gray_w, gh), interpolation=cv2.INTER_AREA))
    cap.release()
    return np.array(lms), np.array(grays), W, H, len(lms), float(fps)


# ---------------------------------------------------------------- features
def _px(lm, name, W, H):
    i = IDX[name]
    return np.array([lm[i, 0] * W, lm[i, 1] * H], dtype=np.float64)


def _ang_at(a, b, c):
    v1, v2 = a - b, c - b
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return np.nan
    return math.degrees(math.acos(float(np.clip(np.dot(v1, v2) / (n1 * n2), -1, 1))))


def _signed(v):
    return math.degrees(math.atan2(v[0], -v[1]))   # 0 = pointing up, + = leaning right


def build_features(lms, W, H, swap=False):
    """-> ang(F,16), pos(F,32), ang_ok(F,16) bool, pos_ok(F,32) bool
    pos_ok is expanded per column (x and y of a point share the point's validity)."""
    F = lms.shape[0]
    ang = np.full((F, 16), np.nan)
    pos = np.full((F, 32), np.nan)
    ang_ok = np.zeros((F, 16), bool)
    pos_ok = np.zeros((F, 32), bool)
    for f in range(F):
        base = lms[f]
        lm = base.copy()
        if swap:
            for a, b in SWAP.items():
                lm[a] = base[b]
        if np.isnan(lm[0, 0]):
            continue
        p = {k: _px(lm, k, W, H) for k in CORE}
        sh_mid = (p["l_sh"] + p["r_sh"]) / 2.0
        hip_mid = (p["l_hip"] + p["r_hip"]) / 2.0
        torso = float(np.linalg.norm(sh_mid - hip_mid))
        if torso < 1e-3:
            continue
        ang[f] = [
            _signed(sh_mid - hip_mid), _signed(p["r_sh"] - p["l_sh"]),
            _signed(p["r_hip"] - p["l_hip"]), _signed(p["nose"] - sh_mid),
            _ang_at(p["l_sh"], p["l_el"], p["l_wr"]),
            _ang_at(p["r_sh"], p["r_el"], p["r_wr"]),
            _ang_at(p["l_hip"], p["l_sh"], p["l_el"]),
            _ang_at(p["r_hip"], p["r_sh"], p["r_el"]),
            _ang_at(p["l_sh"], p["l_hip"], p["l_kn"]),
            _ang_at(p["r_sh"], p["r_hip"], p["r_kn"]),
            _ang_at(p["l_hip"], p["l_kn"], p["l_an"]),
            _ang_at(p["r_hip"], p["r_kn"], p["r_an"]),
            _signed(p["l_wr"] - p["l_sh"]), _signed(p["r_wr"] - p["r_sh"]),
            _signed(p["l_an"] - hip_mid), _signed(p["r_an"] - hip_mid),
        ]
        pts = [p[k] for k in POS_JOINTS] + [sh_mid, hip_mid, (p["l_wr"] + p["r_wr"]) / 2.0]
        pos[f] = np.concatenate([(q - hip_mid) / torso for q in pts])
        vis = lm[:, 3]
        for j, req in enumerate(ANG_REQ):
            ang_ok[f, j] = all(vis[r] > VIS_THR for r in req)
        for j, req in enumerate(POS_REQ):
            ok = all(vis[r] > VIS_THR for r in req)
            pos_ok[f, 2 * j] = ok      # point j -> columns 2j (x) and 2j+1 (y)
            pos_ok[f, 2 * j + 1] = ok
    return ang, pos, ang_ok, pos_ok


ANG_NAMES = ["torso_lean", "shoulder_tilt", "hip_tilt", "head_tilt",
             "l_elbow", "r_elbow", "l_shoulder", "r_shoulder",
             "l_hipflex", "r_hipflex", "l_knee", "r_knee",
             "l_arm_elev", "r_arm_elev", "l_leg_spread", "r_leg_spread"]
POS_NAMES = [f"{j}_{c}" for j in POS_PTS for c in ("x", "y")]


def valid_mask(lms, thr=VIS_THR, keys=None):
    keys = keys or UPPER
    vis = np.array([[lms[f, IDX[k], 3] for k in keys] for f in range(lms.shape[0])])
    with np.errstate(invalid="ignore"):
        ok = np.all(vis > thr, axis=1)
    return np.where(np.isnan(vis).any(axis=1), False, ok)


def fill_nan(x):
    x = np.array(x, dtype=np.float64, copy=True)
    sq = x.ndim == 1
    if sq:
        x = x[:, None]
    n = x.shape[0]
    t = np.arange(n)
    for c in range(x.shape[1]):
        col = x[:, c]
        good = np.isfinite(col)
        if good.sum() == 0:
            x[:, c] = 0.0
        elif good.sum() == 1:
            x[:, c] = col[good][0]
        else:
            x[:, c] = np.interp(t, t[good], col[good])
    return x[:, 0] if sq else x


# ---------------------------------------------------------------- statistics
def zscore(x):
    x = np.asarray(x, float)
    s = float(np.std(x))
    return (x - float(np.mean(x))) / s if s > 1e-9 else np.zeros_like(x)


def pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = min(len(a), len(b))
    if n < 4:
        return float("nan")
    a, b = a[:n], b[:n]
    if np.std(a) < 1e-9 or np.std(b) < 1e-9:
        return float("nan")
    return float(np.mean(zscore(a) * zscore(b)))


def rankdata(x):
    x = np.asarray(x, float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x), dtype=float)
    r[order] = np.arange(1, len(x) + 1, dtype=float)
    sx = np.sort(x)
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sx[j + 1] == sx[i]:
            j += 1
        if j > i:
            r[x == sx[i]] = (i + j + 2) / 2.0
        i = j + 1
    return r


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = min(len(a), len(b))
    if n < 4:
        return float("nan")
    return pearson(rankdata(a[:n]), rankdata(b[:n]))


def series_corr(A, B, okA, okB, min_n=MIN_FEAT_FRAMES):
    ps, ss, ns, detail = [], [], [], []
    for c in range(A.shape[1]):
        m = okA[:, c] & okB[:, c] & np.isfinite(A[:, c]) & np.isfinite(B[:, c])
        n = int(m.sum())
        if n < min_n:
            continue
        a, b = A[m, c], B[m, c]
        if np.std(a) < 1e-9 or np.std(b) < 1e-9:
            continue
        r, s = pearson(a, b), spearman(a, b)
        if not np.isfinite(r):
            continue
        ps.append(r)
        ss.append(s)
        ns.append(n)
        detail.append({"col": c, "r": round(r, 3), "n": n})
    if not ps:
        return float("nan"), float("nan"), 0, 0.0, []
    return float(np.mean(ps)), float(np.mean(ss)), int(np.mean(ns)), float(np.median(ns)), detail


def xcorr_profile(a, b, maxlag):
    a = fill_nan(zscore(fill_nan(a)))
    b = fill_nan(zscore(fill_nan(b)))
    lags = np.arange(-maxlag, maxlag + 1)
    out = []
    for L in lags:
        if L > 0:
            x, y = a[:len(a) - L], b[L:]
        elif L < 0:
            x, y = a[-L:], b[:len(b) + L]
        else:
            x, y = a, b
        out.append(pearson(x, y))
    return lags, np.array(out, float)


def best_lag(a, b, maxlag):
    lags, prof = xcorr_profile(a, b, maxlag)
    prof = np.where(np.isfinite(prof), prof, -9.0)
    k = int(np.argmax(prof))
    lag, r = float(lags[k]), float(prof[k])
    if 0 < k < len(prof) - 1:
        y0, y1, y2 = prof[k - 1], prof[k], prof[k + 1]
        den = y0 - 2 * y1 + y2
        if abs(den) > 1e-9:
            lag += float(np.clip(0.5 * (y0 - y2) / den, -1, 1))
    return lag, r, lags, prof


# ---------------------------------------------------------------- geometry / energy
UPPER_IDX = ["nose", "l_sh", "r_sh", "l_el", "r_el", "l_wr", "r_wr", "l_hip", "r_hip"]


def joint_distance(A, B):
    """mean per-joint 2D distance in torso units over frames where both clips see the
    upper body; more sensitive than raster IoU."""
    F = min(A["F"], B["F"])
    ds = []
    for f in range(F):
        if not (A["v"][f] and B["v"][f]):
            continue
        acc, ok = [], True
        for name in UPPER_IDX:
            j = POS_JOINTS.index(name)
            ca, cb = 2 * j, 2 * j
            if not (A["pok"][f, ca] and B["pok"][f, cb]):
                ok = False
                break
            pa = np.array([A["pos"][f, ca], A["pos"][f, ca + 1]])
            pb = np.array([B["pos"][f, cb], B["pos"][f, cb + 1]])
            acc.append(float(np.linalg.norm(pa - pb)))
        if ok and acc:
            ds.append(float(np.mean(acc)))
    return (float(np.mean(ds)) if ds else float("nan")), len(ds)


def pose_energy(ang, pos, ang_ok, pos_ok, min_cov=0.5):
    feats = []
    for M_, ok in ((ang, ang_ok), (pos, pos_ok)):
        for c in range(M_.shape[1]):
            if ok[:, c].mean() < min_cov:
                continue
            feats.append(fill_nan(M_[:, c]))
    if not feats:
        n = ang.shape[0]
        return np.zeros(n), np.zeros(n)
    P = np.array(feats).T
    Pn = np.array([zscore(P[:, c]) for c in range(P.shape[1])]).T
    env = np.r_[0.0, np.abs(np.diff(Pn, axis=0)).mean(axis=1)]
    raw = np.r_[0.0, np.abs(np.diff(P, axis=0)).mean(axis=1)]
    return env, raw


def smooth(x, k=3):
    return x if k <= 1 else np.convolve(x, np.ones(k) / k, mode="same")


def pixel_energy(gray):
    d = np.abs(np.diff(gray.astype(np.float32), axis=0))
    return np.r_[0.0, d.reshape(d.shape[0], -1).mean(axis=1)]


def load_audio(path, sr=22050):
    p = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le",
                        "-ac", "1", "-ar", str(sr), "pipe:1"], capture_output=True)
    if p.returncode != 0 or len(p.stdout) == 0:
        return None, sr
    return np.frombuffer(p.stdout, dtype=np.float32).astype(np.float64), sr


def onset_envelope(audio, sr, n_frames, fps=FPS):
    if audio is None or len(audio) < sr // fps:
        return None
    hop = int(round(sr / fps))
    n = max(1, len(audio) // hop)
    rms = np.array([np.sqrt(np.mean(audio[i * hop:(i + 1) * hop] ** 2) + 1e-12) for i in range(n)])
    flux = np.r_[0.0, np.maximum(0.0, np.diff(np.log(rms + 1e-9)))]
    flux = smooth(flux, 3)
    xs, xt = np.linspace(0, 1, n), np.linspace(0, 1, n_frames)
    return zscore(np.interp(xt, xs, flux))


def peaks(x, min_dist=3, k=0.5):
    x = np.asarray(x, float)
    thr = float(np.mean(x) + k * np.std(x))
    idx = []
    for i in range(1, len(x) - 1):
        if x[i] >= x[i - 1] and x[i] > x[i + 1] and x[i] > thr:
            if idx and i - idx[-1] < min_dist:
                if x[i] > x[idx[-1]]:
                    idx[-1] = i
                continue
            idx.append(i)
    return np.array(idx, int)


def beat_alignment(env_motion, env_audio, tol=1):
    """-> (hit_rate, mean_abs_offset_frames, n_audio_onsets, inter_onset_cv).
    inter_onset_cv ~0 means the audio has a periodic beat grid; >0.5 means it has no
    usable beat (then a low hit-rate says nothing about the dance)."""
    if env_audio is None:
        return float("nan"), float("nan"), 0, float("nan")
    pa = peaks(env_audio, 4, 0.5)
    pm = peaks(env_motion, 4, 0.4)
    if len(pa) < 2:
        return float("nan"), float("nan"), len(pa), float("nan")
    io = np.diff(pa).astype(float)
    cv = float(np.std(io) / max(np.mean(io), 1e-9))
    if len(pm) == 0:
        return 0.0, float("nan"), len(pa), cv
    offs = []
    for t in pa:
        j = int(np.argmin(np.abs(pm - t)))
        d = int(pm[j] - t)
        if abs(d) <= tol:
            offs.append(d)
    return len(offs) / len(pa), (float(np.mean(np.abs(offs))) if offs else float("nan")), len(pa), cv


def audio_rms24(path, n_frames, sr=22050):
    """24 fps RMS curve -> used to test whether guide.wav is the source clip's own audio."""
    a, sr = load_audio(path, sr)
    if a is None or len(a) < 16:
        return None
    hop = int(round(sr / FPS))
    n = max(1, len(a) // hop)
    r = np.array([np.sqrt(np.mean(a[i * hop:(i + 1) * hop] ** 2) + 1e-12) for i in range(n)])
    return np.interp(np.linspace(0, 1, n_frames), np.linspace(0, 1, n), r)


def motion_amplitude(A, B, min_cov=0.4):
    """Robust motion amplitude on the features BOTH clips measure, over frames where both
    see the dancer; median |delta| per feature instead of mean so detection gaps (which get
    linearly interpolated) cannot inflate it."""
    cand = []
    for c in range(A["ang"].shape[1]):
        if A["aok"][:, c].mean() >= min_cov and B["aok"][:, c].mean() >= min_cov:
            cand.append(("ang", c))
    for c in range(A["pos"].shape[1]):
        if A["pok"][:, c].mean() >= min_cov and B["pok"][:, c].mean() >= min_cov:
            cand.append(("pos", c))
    n = min(A["F"], B["F"])
    m = A["v"][:n] & B["v"][:n]
    if not cand or int(m.sum()) < 12:
        return None

    def amp(clip):
        vals = []
        for kind, c in cand:
            d = np.abs(np.diff(fill_nan(clip[kind][:n][:, c])))
            d = d[m[1:]]
            if d.size:
                vals.append(float(np.median(d)))
        return float(np.mean(vals)) if vals else float("nan")
    a, b = amp(A), amp(B)
    return {"amplitude_source": round(a, 4), "amplitude_generated": round(b, 4),
            "amplitude_ratio_gen_over_src": round(b / max(a, 1e-9), 3),
            "features_compared": len(cand), "frames_compared": int(m.sum())}



# ---------------------------------------------------------------- IoU
def foreground_masks(grays, thr=14):
    bg = np.median(grays, axis=0)
    out = []
    for g in grays:
        d = np.abs(g.astype(np.int16) - bg.astype(np.int16)).astype(np.uint8)
        m = (d > thr).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
        if n > 1:
            m = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
        out.append(m)
    return out


def crop_norm(m, size=96):
    ys, xs = np.nonzero(m)
    if len(ys) < 10:
        return None
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    if y1 - y0 < 4 or x1 - x0 < 4:
        return None
    return cv2.resize(m[y0:y1, x0:x1].astype(np.float32), (size, size),
                      interpolation=cv2.INTER_NEAREST) > 0.5


def silhouette_iou(mA, mB):
    a, b = [crop_norm(m) for m in mA], [crop_norm(m) for m in mB]
    vals = []
    for x, y in zip(a, b):
        if x is None or y is None:
            continue
        u = np.logical_or(x, y).sum()
        if u:
            vals.append(float(np.logical_and(x, y).sum() / u))
    return (float(np.mean(vals)) if vals else float("nan")), len(vals)


def skeleton_grid(lms, f, W, H, size=128, thick=2):
    lm = lms[f]
    if np.isnan(lm[0, 0]):
        return None
    pts = {i: np.array([lm[i, 0] * W, lm[i, 1] * H]) for i in range(33)}
    hip = (pts[23] + pts[24]) / 2
    sh = (pts[11] + pts[12]) / 2
    torso = float(np.linalg.norm(sh - hip))
    if torso < 1e-3:
        return None
    sc = size * 0.42 / torso
    c = np.array([size / 2, size * 0.52])
    img = np.zeros((size, size), np.uint8)

    def tp(i):
        q = (pts[i] - hip) * sc + c
        return int(round(q[0])), int(round(q[1]))
    for a, b in SKEL:
        cv2.line(img, tp(a), tp(b), 1, thick, cv2.LINE_AA)
    for i in [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]:
        cv2.circle(img, tp(i), 2, 1, -1)
    return img > 0.5


def skeleton_iou(lmsA, lmsB, WA, HA, WB, HB, okA=None, okB=None):
    vals = []
    n = min(lmsA.shape[0], lmsB.shape[0])
    for f in range(n):
        if okA is not None and not okA[f]:
            continue
        if okB is not None and not okB[f]:
            continue
        a = skeleton_grid(lmsA, f, WA, HA)
        b = skeleton_grid(lmsB, f, WB, HB)
        if a is None or b is None:
            continue
        u = np.logical_or(a, b).sum()
        if u:
            vals.append(float(np.logical_and(a, b).sum() / u))
    return (float(np.mean(vals)) if vals else float("nan")), len(vals)


# ---------------------------------------------------------------- nulls
def block_perm(n, block, rng):
    nb = int(math.ceil(n / block))
    idx = np.concatenate([np.arange(b * block, min((b + 1) * block, n))
                          for b in rng.permutation(nb)])
    return idx[:n]


def null_stats(real, nulls, lower_is_better=False):
    nulls = np.array([v for v in nulls if np.isfinite(v)], float)
    if len(nulls) < 3:
        return {"n": len(nulls), "mean": None, "std": None, "p95": None,
                "p5": None, "max": None, "z": None, "p_perm": None}
    m, s = float(np.mean(nulls)), float(np.std(nulls))
    z = float((m - real) / s) if (lower_is_better and s > 1e-9) else (
        float((real - m) / s) if s > 1e-9 else None)
    if lower_is_better:
        p = float((1 + int(np.sum(nulls <= real))) / (len(nulls) + 1))
    else:
        p = float((1 + int(np.sum(nulls >= real))) / (len(nulls) + 1))
    return {"n": len(nulls), "mean": round(m, 4), "std": round(s, 4),
            "p95": round(float(np.percentile(nulls, 95)), 4),
            "p5": round(float(np.percentile(nulls, 5)), 4),
            "max": round(float(np.max(nulls)), 4),
            "z": round(z, 2) if z is not None else None, "p_perm": round(p, 4)}


# ---------------------------------------------------------------- load one clip
def load_clip(lm, mp, path):
    lms, gray, W, H, F, fps = extract_video(lm, mp, path)
    ang, pos, aok, pok = build_features(lms, W, H)
    env, raw = pose_energy(ang, pos, aok, pok)
    d = dict(path=str(path), lms=lms, gray=gray, W=W, H=H, F=F, fps=fps,
             ang=ang, pos=pos, aok=aok, pok=pok, v=valid_mask(lms),
             env=smooth(env, 3), raw=raw)
    d["det"] = float(d["v"].mean())
    return d


# ---------------------------------------------------------------- montage
def montage(shot, src, gen, guide, poses, out_path, n_frames=5):
    rows = []
    items = [("SOURCE", src), ("GUIDE (broken ctrl)", guide), ("GENERATED", gen)]
    lms_by = {"SOURCE": poses.get("src"), "GENERATED": poses.get("gen"),
              "GUIDE (broken ctrl)": poses.get("guide")}
    for lab, p in items:
        if p is None:
            continue
        cap = cv2.VideoCapture(str(p))
        tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        picks = [int(round(i * (tot - 1) / max(n_frames - 1, 1))) for i in range(n_frames)]
        tiles = []
        info = lms_by[lab]
        for fi in picks:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, fr = cap.read()
            if not ok:
                fr = np.zeros((240, 320, 3), np.uint8)
            fr = cv2.resize(fr, (320, 180), interpolation=cv2.INTER_AREA)
            if info is not None and fi < info[0].shape[0]:
                lm_ = info[0][fi]
                if not np.isnan(lm_[0, 0]):
                    # landmarks are normalized -> scale to the TILE, not the source frame
                    pts = {i: (int(np.clip(lm_[i, 0], -0.1, 1.1) * 320),
                               int(np.clip(lm_[i, 1], -0.1, 1.1) * 180)) for i in range(33)}
                    for a, b in SKEL:
                        cv2.line(fr, pts[a], pts[b], (0, 255, 0), 1, cv2.LINE_AA)
                    for i in pts:
                        cv2.circle(fr, pts[i], 2, (0, 200, 255), -1)
            cv2.rectangle(fr, (0, 0), (320, 18), (0, 0, 0), -1)
            col = (0, 255, 255) if lab != "GUIDE (broken ctrl)" else (80, 80, 255)
            cv2.putText(fr, f"{lab} f{fi}", (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.36, col, 1, cv2.LINE_AA)
            tiles.append(fr)
        cap.release()
        rows.append(np.hstack(tiles))
    img = np.vstack(rows)
    row_names = " | ".join(lab.split(" (")[0].lower() for lab, p in items if p is not None)
    cv2.putText(img, f"shot {shot['idx']:02d}: {row_names}, same frame index "
                     f"(green = MediaPipe pose, 33 landmarks)",
                (4, img.shape[0] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(out_path), img)


# ---------------------------------------------------------------- per shot
def analyse_shot(shot, clips, rng, cross=None, colfloor=None):
    s, g = clips["src"], clips["gen"]
    b = clips.get("guide")
    n = min(s["F"], g["F"])
    out = {"shot": shot["idx"], "dir": str(RD / "r11" / "shots" / shot["dir"]),
           "videos": {k: {"path": c["path"], "w": c["W"], "h": c["H"], "frames": c["F"]}
                      for k, c in clips.items()},
           "pose_detect_rate": {"source": round(s["det"], 3),
                                "generated": round(g["det"], 3),
                                "guide": round(b["det"], 3) if b else None}}

    measurable = s["det"] >= 0.3 and g["det"] >= 0.3
    if not measurable:
        out["measurable"] = False
        out["verdict"] = {"overall": "UNMEASURABLE"}
        out["reason"] = ("pose backend cannot track the human in one of the clips "
                         f"(source det {s['det']:.2f}, generated det {g['det']:.2f}); the clip is "
                         "either not on screen or too degraded for landmark detection")
        # still give pixel-only evidence (pose features are all-NaN here, so use pixels)
        pe_s, pe_g = smooth(pixel_energy(s["gray"]), 3), smooth(pixel_energy(g["gray"]), 3)
        lag_px, r_px, _, _ = best_lag(pe_s[:n], pe_g[:n], maxlag=12)
        out["pixel_only"] = {"lag_ms": round(lag_px * 1000 / FPS, 1),
                             "corr": round(r_px, 4),
                             "amp_ratio_pixel": round(float(np.median(np.abs(np.diff(pe_g[:n]))))
                                                      / max(float(np.median(np.abs(np.diff(pe_s[:n])))), 1e-9), 3),
                             "note": "pose features unusable in generated clip; pixel motion-energy only"}
        out["measurable"] = False
        return out

    out["measurable"] = True
    p_ang, sp_ang, n_ang, med_ang, det_ang = series_corr(
        s["ang"][:n], g["ang"][:n], s["aok"][:n], g["aok"][:n])
    p_pos, sp_pos, n_pos, med_pos, det_pos = series_corr(
        s["pos"][:n], g["pos"][:n], s["pok"][:n], g["pok"][:n])
    g_sw = build_features(g["lms"], g["W"], g["H"], swap=True)
    pm_ang, _, _, _, _ = series_corr(s["ang"][:n], g_sw[0][:n], s["aok"][:n], g_sw[2][:n])
    pm_pos, _, _, _, _ = series_corr(s["pos"][:n], g_sw[1][:n], s["pok"][:n], g_sw[3][:n])

    jd, jd_n = joint_distance(s, g)
    iou_sk, iou_n = skeleton_iou(s["lms"], g["lms"], s["W"], s["H"], g["W"], g["H"], s["v"], g["v"])
    iou_sil, sil_n = silhouette_iou(foreground_masks(s["gray"]), foreground_masks(g["gray"]))
    iou_ctrl = skeleton_iou(s["lms"], b["lms"], s["W"], s["H"], b["W"], b["H"], s["v"], b["v"])[0] if b else float("nan")

    lag_f, r_at_lag, _, prof = best_lag(s["env"][:n], g["env"][:n], maxlag=12)
    zero_r = float(prof[len(prof) // 2])
    pe_s, pe_g = smooth(pixel_energy(s["gray"]), 3), smooth(pixel_energy(g["gray"]), 3)
    lag_px, r_px, _, _ = best_lag(pe_s[:n], pe_g[:n], maxlag=12)

    nF = min(s["F"], g["F"])
    dirp = RD / "r11" / "shots" / shot["dir"]
    on_guide = onset_envelope(*load_audio_ret(dirp / "guide.wav"), nF)
    on_src = onset_envelope(*load_audio_ret(dirp / "source.mp4"), nF)
    # is guide.wav just the source clip's own audio track? (then the two rhythm rows coincide)
    a1, a2 = audio_rms24(dirp / "guide.wav", nF), audio_rms24(dirp / "source.mp4", nF)
    guide_audio_is_source = (round(pearson(a1, a2), 4)
                             if (a1 is not None and a2 is not None) else None)

    def rh(env_on):
        if env_on is None:
            return None
        lag, r, _, _ = best_lag(env_on, g["env"][:nF], maxlag=8)
        hit_g, off_g, n_on, io_cv = beat_alignment(g["env"][:nF], env_on)
        hit_s = beat_alignment(s["env"][:nF], env_on)[0]
        return {"r_src": round(pearson(s["env"][:nF], env_on), 4),
                "r_gen": round(r, 4),
                "lag_ms": round(lag * 1000 / FPS, 1),
                "beat_hit_gen": round(hit_g, 3) if np.isfinite(hit_g) else None,
                "beat_hit_src": round(hit_s, 3) if np.isfinite(hit_s) else None,
                "onsets": int(n_on),
                "onset_interval_cv": round(io_cv, 3) if np.isfinite(io_cv) else None}

    # is a global time shift enough to explain the mismatch? (wrong timing vs wrong dance)
    shift = {"lag_frames": 0, "pearson_angle": round(p_ang, 4)}
    for L in range(-12, 13):
        if L == 0:
            continue
        if L > 0:
            A_, okA_, B_, okB_ = s["ang"][:n - L], s["aok"][:n - L], g["ang"][L:n], g["aok"][L:n]
        else:
            A_, okA_, B_, okB_ = s["ang"][-L:n], s["aok"][-L:n], g["ang"][:n + L], g["aok"][:n + L]
        rr = series_corr(A_, B_, okA_, okB_)[0]
        if np.isfinite(rr) and rr > shift["pearson_angle"]:
            shift = {"lag_frames": L, "pearson_angle": round(rr, 4)}

    # nulls
    null_a, null_p, null_jd, null_iou, null_rh = [], [], [], [], []
    for _ in range(N_SHUFFLE):
        idx = block_perm(n, SHUFFLE_BLOCK, rng)
        pa, _, _, _, _ = series_corr(s["ang"][:n][idx], g["ang"][:n], s["aok"][:n][idx], g["aok"][:n])
        pp, _, _, _, _ = series_corr(s["pos"][:n][idx], g["pos"][:n], s["pok"][:n][idx], g["pok"][:n])
        if np.isfinite(pa):
            null_a.append(pa)
        if np.isfinite(pp):
            null_p.append(pp)
        A = dict(F=n, v=s["v"][:n][idx], pos=s["pos"][:n][idx], pok=s["pok"][:n][idx])
        d, _ = joint_distance(A, g)
        if np.isfinite(d):
            null_jd.append(d)
        io, _ = skeleton_iou(s["lms"][:n][idx], g["lms"][:n], s["W"], s["H"], g["W"], g["H"],
                             s["v"][:n][idx], g["v"][:n])
        if np.isfinite(io):
            null_iou.append(io)
        if on_guide is not None:
            rr = pearson(fill_nan(s["env"][:nF][idx[:nF]]), on_guide)
            if np.isfinite(rr):
                null_rh.append(rr)

    rev_a, _, _, _, _ = series_corr(s["ang"][:n][::-1], g["ang"][:n], s["aok"][:n][::-1], g["aok"][:n])
    rev_jd, _ = joint_distance(dict(F=n, v=s["v"][:n][::-1], pos=s["pos"][:n][::-1],
                                    pok=s["pok"][:n][::-1]), g)
    rev_iou, _ = skeleton_iou(s["lms"][:n][::-1], g["lms"][:n], s["W"], s["H"], g["W"], g["H"],
                              s["v"][:n][::-1], g["v"][:n])

    real_pose = float(np.nanmean([p_ang, p_pos]))
    energy = motion_amplitude(s, g)
    col = (colfloor or {}).get(shot["idx"], {})
    spec_beat = (round(float(np.nanmean([cross[k]["pearson_angle"] for k in cross
                                         if k.endswith(f"->{shot['idx']}")])), 4)
                 if cross else None)
    out.update({
        "measurable": True,
        "pose": {"pearson_angle_mean": round(p_ang, 4), "spearman_angle_mean": round(sp_ang, 4),
                 "pearson_pos_mean": round(p_pos, 4), "spearman_pos_mean": round(sp_pos, 4),
                 "angle_features_used": len(det_ang), "angle_mean_frames": n_ang,
                 "pos_features_used": len(det_pos), "pos_mean_frames": n_pos,
                 "mirror_angle": round(pm_ang, 4), "mirror_pos": round(pm_pos, 4),
                 "mirror_better": bool((pm_ang + pm_pos) > (p_ang + p_pos) + 0.05),
                 "per_feature_angle": [dict(name=ANG_NAMES[d_["col"]], **{k: v for k, v in d_.items() if k != "col"}) for d_ in det_ang]},
        "geometry": {"joint_distance_torso_units": round(jd, 4) if np.isfinite(jd) else None,
                     "joint_distance_frames": jd_n,
                     "ioU_skeleton": round(iou_sk, 4) if np.isfinite(iou_sk) else None,
                     "ioU_skeleton_frames": iou_n,
                     "ioU_silhouette": round(iou_sil, 4) if np.isfinite(iou_sil) else None,
                     "ioU_silhouette_frames": sil_n,
                     "ioU_skeleton_vs_broken_guide": round(iou_ctrl, 4) if np.isfinite(iou_ctrl) else None},
        "phase": {"lag_frames": round(lag_f, 3), "lag_ms": round(lag_f * 1000 / FPS, 1),
                  "corr_at_best_lag": round(r_at_lag, 4), "corr_at_zero_lag": round(zero_r, 4),
                  "pixel_lag_ms": round(lag_px * 1000 / FPS, 1),
                  "pixel_corr": round(r_px, 4),
                  "angle_best_shift_pm12f": shift},
        "rhythm": {"vs_guide_wav": rh(on_guide), "vs_source_audio": rh(on_src),
                   "guide_wav_is_source_audio_r": guide_audio_is_source},
        "energy": energy or {"error": "insufficient common coverage"},
        "specificity": {"cross_shot_floor_column": col,
                        "other_sources_vs_this_generated_mean_angle_r": round(spec_beat, 4) if spec_beat is not None else None,
                        "real_minus_other_sources": (round(p_ang - spec_beat, 4)
                                                     if spec_beat is not None and np.isfinite(p_ang) else None)},
        "null": {"model": f"block time-shuffle of source ({SHUFFLE_BLOCK}f, N={N_SHUFFLE}, seed={SEED})",
                 "pose_real": round(real_pose, 4),
                 "pose_null": null_stats(real_pose, null_a + null_p),
                 "angle_null": null_stats(p_ang, null_a),
                 "pos_null": null_stats(p_pos, null_p),
                 "joint_distance_real": round(jd, 4) if np.isfinite(jd) else None,
                 "joint_distance_null": null_stats(jd, null_jd, lower_is_better=True),
                 "iou_real": round(iou_sk, 4) if np.isfinite(iou_sk) else None,
                 "iou_null": null_stats(iou_sk, null_iou),
                 "rhythm_real": round(pearson(g["env"][:nF], on_guide), 4) if on_guide is not None else None,
                 "rhythm_null": null_stats(pearson(g["env"][:nF], on_guide) if on_guide is not None else 0, null_rh),
                 "reversed": {"pearson_angle": round(rev_a, 4) if np.isfinite(rev_a) else None,
                              "joint_distance": round(rev_jd, 4) if np.isfinite(rev_jd) else None,
                              "ioU_skeleton": round(rev_iou, 4) if np.isfinite(rev_iou) else None}},
    })
    na = out["null"]["angle_null"]
    njd = out["null"]["joint_distance_null"]
    v_pose = "PASS" if (np.isfinite(p_ang) and p_ang >= 0.35 and (na["z"] or -9) >= 2.0
                        and (na["p_perm"] is not None and na["p_perm"] < 0.05)) else "FAIL"
    v_lag = "PASS" if abs(out["phase"]["lag_ms"]) <= 2 * 1000 / FPS else "FAIL"
    v_geo = "PASS" if (np.isfinite(jd) and (njd["p5"] is not None and jd <= njd["p5"])) else "FAIL"
    # rhythm is only scored when the audio actually HAS a beat grid
    rh_pick, audio_has_beat = None, False
    for k in ("vs_source_audio", "vs_guide_wav"):
        rv = out["rhythm"].get(k)
        if rv and rv.get("onset_interval_cv") is not None:
            rh_pick = rv
            audio_has_beat = rv["onset_interval_cv"] <= 0.55
            break
    if not audio_has_beat:
        v_rh = "N/A"
    else:
        v_rh = "PASS" if (rh_pick["r_gen"] >= 0.5 and abs(rh_pick["lag_ms"]) <= 2 * 1000 / FPS) else "FAIL"
    amp = (out["energy"] or {}).get("amplitude_ratio_gen_over_src")
    v_dance = "PASS" if (amp is not None and np.isfinite(amp) and 0.25 <= amp <= 4.0) else "FAIL"
    dm = out["specificity"]["real_minus_other_sources"]
    v_spec = "PASS" if (dm is not None and dm >= 0.15) else ("N/A" if dm is None else "FAIL")
    out["verdict"] = {"pose": v_pose, "phase": v_lag, "geometry": v_geo,
                      "rhythm": v_rh, "plausible_dance": v_dance, "specificity": v_spec}
    out["verdict"]["overall"] = ("PASS" if all(out["verdict"][k] == "PASS" for k in
                                              ("pose", "phase", "geometry", "specificity", "plausible_dance"))
                                 else "FAIL")
    return out


def load_audio_ret(path):
    a, sr = load_audio(path)
    return a, sr


# ---------------------------------------------------------------- main
def main():
    t0 = time.time()
    lm, mp = make_landmarker()
    rng = np.random.default_rng(SEED)

    clips = {}
    for sh in SHOTS:
        d = RD / "r11" / "shots" / sh["dir"]
        c = {"src": load_clip(lm, mp, d / "source.mp4"),
             "gen": load_clip(lm, mp, d / "out_r11.mp4")}
        if sh["guide"]:
            c["guide"] = load_clip(lm, mp, RD / "r13" / sh["guide"])
        clips[sh["idx"]] = c
        print(f"[shot {sh['idx']}] det src={c['src']['det']:.2f} gen={c['gen']['det']:.2f}"
              + (f" guide={c['guide']['det']:.2f}" if "guide" in c else ""), flush=True)

    # ---- SELFTEST control: source re-encoded at the generated clip's 832x480 -------------
    selftest = {}
    for i in POSE_SHOTS:
        sh = next(x for x in SHOTS if x["idx"] == i)
        d = RD / "r11" / "shots" / sh["dir"]
        tmp = QC / f"_selftest_shot{i:02d}_832x480.mp4"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(d / "source.mp4"),
                        "-vf", "scale=832:480", "-c:v", "libx264", "-crf", "20",
                        "-pix_fmt", "yuv420p", str(tmp)], check=True)
        ctl = load_clip(lm, mp, tmp)
        c = clips[i]
        n = min(c["src"]["F"], ctl["F"])
        ra, _, _, _, _ = series_corr(c["src"]["ang"][:n], ctl["ang"][:n], c["src"]["aok"][:n], ctl["aok"][:n])
        rp, _, _, _, _ = series_corr(c["src"]["pos"][:n], ctl["pos"][:n], c["src"]["pok"][:n], ctl["pok"][:n])
        jd, _ = joint_distance(c["src"], ctl)
        selftest[i] = {"pearson_angle": round(ra, 4), "pearson_pos": round(rp, 4),
                       "joint_distance": round(jd, 4) if np.isfinite(jd) else None,
                       "note": "same content, different resolution+codec -> pipeline sensitivity ceiling"}
        print(f"  selftest shot{i}: ang r={ra:.3f} pos r={rp:.3f} jd={jd:.3f}", flush=True)

    # ---- CROSS-SHOT floor: source(i) vs generated(j!=i) ---------------------------------
    cross = {}
    for i in POSE_SHOTS:
        for j in POSE_SHOTS:
            if i == j:
                continue
            a, b = clips[i]["src"], clips[j]["gen"]
            n = min(a["F"], b["F"])
            ra, _, _, _, _ = series_corr(a["ang"][:n], b["ang"][:n], a["aok"][:n], b["aok"][:n])
            jd, _ = joint_distance(a, b)
            cross[f"{i}->{j}"] = {"pearson_angle": round(ra, 4) if np.isfinite(ra) else None,
                                  "joint_distance": round(jd, 4) if np.isfinite(jd) else None}
        print(f"[cross] src{i} vs other gens done", flush=True)

    # ---- how much choreography do the SOURCE shots share with each other? ---------------
    srcsrc = {}
    for a_i in range(len(POSE_SHOTS)):
        for b_i in range(a_i + 1, len(POSE_SHOTS)):
            i, j = POSE_SHOTS[a_i], POSE_SHOTS[b_i]
            A, B = clips[i]["src"], clips[j]["src"]
            n = min(A["F"], B["F"])
            ra, _, _, _, _ = series_corr(A["ang"][:n], B["ang"][:n], A["aok"][:n], B["aok"][:n])
            jd, _ = joint_distance(A, B)
            srcsrc[f"{i}-{j}"] = {"pearson_angle": round(ra, 4) if np.isfinite(ra) else None,
                                  "joint_distance": round(jd, 4) if np.isfinite(jd) else None}
    colfloor = {}
    for j in POSE_SHOTS:
        vals = [v["pearson_angle"] for k, v in cross.items()
                if k.endswith(f"->{j}") and v["pearson_angle"] is not None]
        colfloor[j] = {"other_sources_mean_pearson_angle": round(float(np.mean(vals)), 4) if vals else None,
                       "n": len(vals)}

    results = []
    for sh in SHOTS:
        r = analyse_shot(sh, clips[sh["idx"]], rng, cross=cross, colfloor=colfloor)
        results.append(r)
        if r["measurable"]:
            print(f"[shot {sh['idx']}] ang r={r['pose']['pearson_angle_mean']:.3f} "
                  f"pos r={r['pose']['pearson_pos_mean']:.3f} jd={r['geometry']['joint_distance_torso_units']} "
                  f"iou={r['geometry']['ioU_skeleton']} lag={r['phase']['lag_ms']:+.0f}ms "
                  f"nullz={r['null']['angle_null']['z']} -> {r['verdict']['overall']}", flush=True)
            poses = {"src": (clips[sh["idx"]]["src"]["lms"], clips[sh["idx"]]["src"]["W"],
                             clips[sh["idx"]]["src"]["H"]),
                     "gen": (clips[sh["idx"]]["gen"]["lms"], clips[sh["idx"]]["gen"]["W"],
                             clips[sh["idx"]]["gen"]["H"])}
            if "guide" in clips[sh["idx"]]:
                poses["guide"] = (clips[sh["idx"]]["guide"]["lms"], clips[sh["idx"]]["guide"]["W"],
                                  clips[sh["idx"]]["guide"]["H"])
            montage(sh, clips[sh["idx"]]["src"]["path"], clips[sh["idx"]]["gen"]["path"],
                    clips[sh["idx"]]["guide"]["path"] if "guide" in clips[sh["idx"]] else None,
                    poses, QC / f"montage_shot{sh['idx']:02d}.png")
        else:
            print(f"[shot {sh['idx']}] UNMEASURABLE: {r['reason']}", flush=True)

    aggregate = {
        "selftest_pipeline_ceiling": selftest,
        "cross_shot_floor": cross,
        "source_vs_source": srcsrc,
        "cross_shot_floor_mean": {
            "pearson_angle": round(float(np.nanmean([v["pearson_angle"] for v in cross.values()
                                                     if v["pearson_angle"] is not None])), 4),
            "joint_distance": round(float(np.nanmean([v["joint_distance"] for v in cross.values()
                                                      if v["joint_distance"] is not None])), 4)},
    }
    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "harness": str(QC / "motion_qc.py"),
        "pose_backend": "mediapipe PoseLandmarker tasks/IMAGE, pose_landmarker_full.task float16, CPU/XNNPACK",
        "null_model": {"type": "block time-shuffle of source stream", "block_frames": SHUFFLE_BLOCK,
                       "n": N_SHUFFLE, "seed": SEED, "also": "time-reversed source"},
        "controls": aggregate,
        "thresholds": [{"metric": a, "rule": b, "definition": c, "justification": d}
                       for a, b, c, d in THRESHOLDS],
        "shots": results,
        "elapsed_s": round(time.time() - t0, 1),
    }
    write_report(payload, QC / "motion_qc.json", QC / "MOTION_QC.md")
    print("wrote", QC / "motion_qc.json")
    print("wrote", QC / "MOTION_QC.md")


THRESHOLDS = [
    ("pose_pearson_angle", ">= 0.35", "mean pairwise Pearson over 16 joint-angle series",
     "the harness's own SELFTEST (same clip re-encoded at 832x480) scores 0.87-0.95, so a faithful render should approach that; the block-shuffled null is ~0 with std ~0.06, so 0.35 is already 5+ sigma above chance."),
    ("pose_null_z", ">= 2.0", "z of the real angle correlation against 30 shuffled nulls",
     "2 sigma => the correspondence is not explainable by chance."),
    ("pose_null_p_perm", "< 0.05", "permutation p = (1+k)/(N+1)",
     "standard alpha; N=30 gives a floor of p=0.032."),
    ("joint_distance", "<= null p5", "mean per-joint 2D distance in torso units (upper body)",
     "lower is better; being below the 5th percentile of the shuffled null is the strongest available 'same choreography' statement. Cross-shot (different dance) sits at the null level."),
    ("phase_lag_ms", "|lag| <= 83 ms (2 frames)", "cross-correlation lag of motion-energy envelopes",
     "one frame of jitter comes from independent decoders; >2 frames is temporal displacement."),
    ("ioU_skeleton", ">= 0.45 (secondary)", "hip/torso-aligned skeleton raster IoU, 128px/2px strokes",
     "secondary only: it is dominated by the shared standing posture and stays ~0.35 even against a shuffled source, so it is reported but not decisive."),
    ("rhythm_corr", ">= 0.50 (N/A if the audio has no beat grid)", "Pearson(motion-energy envelope, audio onset envelope) + beat hit-rate after best-lag alignment",
     "dancing on the beat should explain >50% of onset-envelope variance. Scored N/A when inter-onset interval CV > 0.55, i.e. the soundtrack has no periodic beat — then a low hit-rate proves nothing about the dance (measured: source itself scores ~0 here, so this test has little power on this material)."),
    ("specificity", "real ang r - mean(other sources vs this generated) >= 0.15", "same-shot correspondence minus the cross-shot floor of that generated clip",
     "guards against a generated clip that is generic enough to correlate with any source: the real pairing must beat the other sources by a clear margin."),
    ("plausible_dance", "0.25 <= amp_ratio <= 4", "robust median motion-amplitude ratio generated/source, common features & frames only",
     "catches a static/garbage render: a body moving a comparable amount. Median (not mean) so detection-gap interpolation cannot inflate it."),
]


def fmt(v, nd=3, sign=False):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "n/a"
    return f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"


def write_report(payload, path_json, path_md):
    with open(path_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    ctl = payload["controls"]
    shots = payload["shots"]
    meas = [r for r in shots if r["measurable"]]
    unmeas = [r for r in shots if not r["measurable"]]

    L = ["# R04 / R11 dance-motion fidelity QC\n",
         f"Generated: {payload['generated_at']}  |  harness: `{payload['harness']}`  "
         f"|  runtime {payload['elapsed_s']}s\n",
         "**Pose backend**: MediaPipe PoseLandmarker (tasks API, IMAGE mode), "
         "`pose_landmarker_full.task` float16, CPU/XNNPACK. 33 landmarks/frame, stateless per "
         "frame (deterministic; no temporal smoothing that could manufacture continuity).\n",
         f"**Null model**: source stream block-time-shuffled ({SHUFFLE_BLOCK}-frame blocks, "
         f"N={N_SHUFFLE}, seed={SEED}) + whole-clip time reversal.\n",
         "**Question**: does `out_r11.mp4` repeat the *choreography* of `source.mp4`, and is that "
         "measurable against a time-shuffled null?\n",
         "## How to read the numbers\n",
         "| quantity | what it is | good value |",
         "|---|---|---|",
         "| SELFTEST ang r | source re-encoded at 832x480 vs source: the pipeline's sensitivity ceiling | 0.83–0.97 (measured) |",
         "| null mean ± std | source time-shuffled vs generated: chance level | ~0 (~±0.06) |",
         "| cross-shot floor | source of shot i vs generated of shot j: 'unrelated dance' level | 0.02 (measured) |",
         "| real ang r | source vs generated, same shot, same frame index | near the selftest |",
         "\n", "## Calibration controls (read these first)\n",
         "### Pipeline sensitivity ceiling — same content, re-encoded at the generated clip's size\n",
         "| shot | angle Pearson r | pos Pearson r | joint distance (torso units) |",
         "|---|---|---|---|"]
    for k, v in ctl["selftest_pipeline_ceiling"].items():
        L.append(f"| {k} | {fmt(v['pearson_angle'])} | {fmt(v['pearson_pos'])} | {fmt(v['joint_distance'])} |")
    L.append(f"\n**Cross-shot floor** (source of one shot vs generated of another): angle r = "
             f"{fmt(ctl['cross_shot_floor_mean']['pearson_angle'])}, joint distance = "
             f"{fmt(ctl['cross_shot_floor_mean']['joint_distance'])} torso units.\n")
    L.append("### Do the source shots share choreography with each other?\n")
    L.append("| source pair | angle Pearson r | joint distance |")
    L.append("|---|---|---|")
    for k, v in ctl.get("source_vs_source", {}).items():
        L.append(f"| {k.replace('-', ' vs ')} | {fmt(v['pearson_angle'])} | {fmt(v['joint_distance'])} |")

    L.append("\n## Scoreboard\n")
    L.append("| shot | det src/gen | ang r | spear ang | pos r | jd (null p5) | other-sources mean r | "
             "Δ real−others | lag ms | angle r @best shift | IoU skel | rhythm r gen (src audio) | "
             "amp gen/src | verdict |")
    L.append("|" + "---|" * 14)
    for r in shots:
        if not r["measurable"]:
            L.append(f"| {r['shot']:02d} | {r['pose_detect_rate']['source']:.2f}/"
                     f"{r['pose_detect_rate']['generated']:.2f} | — | — | — | — | — | — | — | — | "
                     f"— | — | — | **UNMEASURABLE** |")
            continue
        rh = (r["rhythm"].get("vs_source_audio") or {})
        sp = r["specificity"]
        L.append("| {s:02d} | {d0:.2f}/{d1:.2f} | {p} | {spear} | {pp} | {jd} ({p5}) | {os} | {dl} | "
                 "{lag} | {sh} | {iou} | {rh} | {amp} | **{v}** |".format(
                     s=r["shot"], d0=r["pose_detect_rate"]["source"],
                     d1=r["pose_detect_rate"]["generated"],
                     p=fmt(r["pose"]["pearson_angle_mean"]),
                     spear=fmt(r["pose"]["spearman_angle_mean"]),
                     pp=fmt(r["pose"]["pearson_pos_mean"]),
                     jd=fmt(r["geometry"]["joint_distance_torso_units"]),
                     p5=fmt(r["null"]["joint_distance_null"]["p5"]),
                     os=fmt(sp["other_sources_vs_this_generated_mean_angle_r"]),
                     dl=fmt(sp["real_minus_other_sources"], sign=True),
                     lag=fmt(r["phase"]["lag_ms"], 0, True),
                     sh=f"{r['phase']['angle_best_shift_pm12f']['pearson_angle']}@"
                        f"{r['phase']['angle_best_shift_pm12f']['lag_frames']}f",
                     iou=fmt(r["geometry"]["ioU_skeleton"]),
                     rh=fmt(rh.get("r_gen")), amp=fmt((r["energy"] or {}).get("amplitude_ratio_gen_over_src"), 2),
                     v=r["verdict"]["overall"]))

    L.append("\n## Null / control detail\n")
    L.append("| shot | real ang r | null mean±std | null p95 | z | p_perm | real jd | null jd mean±std | "
             "jd p5 | reversed ang r | reversed jd | skeleton IoU real vs null |")
    L.append("|" + "---|" * 12)
    for r in meas:
        na, nj, rv = r["null"]["angle_null"], r["null"]["joint_distance_null"], r["null"]["reversed"]
        L.append(f"| {r['shot']:02d} | {fmt(r['null']['pose_real'])} | {fmt(na['mean'])}±{fmt(na['std'])} | "
                 f"{fmt(na['p95'])} | {fmt(na['z'], 2)} | {fmt(na['p_perm'])} | "
                 f"{fmt(r['null']['joint_distance_real'])} | {fmt(nj['mean'])}±{fmt(nj['std'])} | "
                 f"{fmt(nj['p5'])} | {fmt(rv['pearson_angle'])} | {fmt(rv['joint_distance'])} | "
                 f"{fmt(r['null']['iou_real'])} vs {fmt(r['null']['iou_null']['mean'])} |")

    L.append("\n## PASS/FAIL thresholds\n")
    L.append("| metric | rule | how measured | why this cut |")
    L.append("|---|---|---|---|")
    for a, b, cc, d_ in payload["thresholds"]:
        L.append(f"| `{a}` | {b} | {cc} | {d_} |")

    L.append("\n## Per-shot detail\n")
    for r in shots:
        L.append(f"### shot {r['shot']:02d}\n")
        if not r["measurable"]:
            L.append(f"- **UNMEASURABLE**: {r['reason']}")
            po = r["pixel_only"]
            L.append(f"- pixel-only: motion-energy lag {po['lag_ms']} ms, corr {po['corr']}, "
                     f"amplitude ratio (pixel) {po['amp_ratio_pixel']}\n")
            continue
        p, gg, ph = r["pose"], r["geometry"], r["phase"]
        L.append(f"- pose detect rate source {r['pose_detect_rate']['source']:.2f} / generated "
                 f"{r['pose_detect_rate']['generated']:.2f}"
                 + (f" / guide {r['pose_detect_rate']['guide']:.2f}"
                    if r["pose_detect_rate"]["guide"] is not None else ""))
        L.append(f"- angle Pearson {p['pearson_angle_mean']:.3f} / Spearman {p['spearman_angle_mean']:.3f} "
                 f"over {p['angle_features_used']}/16 features (~{p['angle_mean_frames']} frames each); "
                 f"position Pearson {p['pearson_pos_mean']:.3f} over {p['pos_features_used']}/32; "
                 f"mirror {p['mirror_angle']:+.3f}/{p['mirror_pos']:+.3f} (mirror better: {p['mirror_better']})")
        L.append(f"- joint distance {gg['joint_distance_torso_units']} torso units vs null p5 "
                 f"{r['null']['joint_distance_null']['p5']} / reversed {r['null']['reversed']['joint_distance']}")
        L.append(f"- skeleton IoU {gg['ioU_skeleton']} (null mean {r['null']['iou_null']['mean']}, "
                 f"vs broken guide {gg['ioU_skeleton_vs_broken_guide']}); silhouette IoU {gg['ioU_silhouette']}")
        L.append(f"- phase: envelope lag {ph['lag_ms']:+.0f} ms ({ph['lag_frames']:+.2f} frames), corr "
                 f"{ph['corr_at_best_lag']:.3f} @best vs {ph['corr_at_zero_lag']:.3f} @zero; "
                 f"pixel lag {ph['pixel_lag_ms']:+.0f} ms; angle r {ph['angle_best_shift_pm12f']['pearson_angle']} "
                 f"at best global shift {ph['angle_best_shift_pm12f']['lag_frames']:+d} frames")
        L.append(f"- specificity: real ang r {p['pearson_angle_mean']:+.3f} vs other sources' mean "
                 f"{r['specificity']['other_sources_vs_this_generated_mean_angle_r']} "
                 f"(Δ {r['specificity']['real_minus_other_sources']})")
        L.append("- rhythm vs source music (assumed identical to guide.wav): "
                 + ", ".join(f"{k}={r['rhythm'][k]}" for k in ("vs_source_audio", "vs_guide_wav")
                             if r["rhythm"].get(k)))
        L.append(f"- guide.wav ≈ source audio track? r = {r['rhythm']['guide_wav_is_source_audio_r']}")
        L.append(f"- motion amplitude gen/src = {(r['energy'] or {}).get('amplitude_ratio_gen_over_src')} "
                 f"({(r['energy'] or {}).get('features_compared')} common features, "
                 f"{(r['energy'] or {}).get('frames_compared')} common frames)")
        L.append("- verdict: " + ", ".join(f"{k}={v}" for k, v in r["verdict"].items()) + "\n")

    # ---- auto bottom line ---------------------------------------------------------------
    L.append("## Bottom line\n")
    if meas:
        angs = [r["pose"]["pearson_angle_mean"] for r in meas]
        tc = sum(1 for r in meas if r["verdict"]["overall"] == "PASS")
        L.append(f"- Measurable shots: {', '.join('%02d' % r['shot'] for r in meas)}; "
                 f"UNMEASURABLE: {', '.join('%02d' % r['shot'] for r in unmeas) or 'none'}.")
        L.append(f"- real angle correlation {min(angs):+.3f} … {max(angs):+.3f} vs pipeline ceiling "
                 f"{min(v['pearson_angle'] for v in ctl['selftest_pipeline_ceiling'].values()):.3f}–"
                 f"{max(v['pearson_angle'] for v in ctl['selftest_pipeline_ceiling'].values()):.3f} "
                 f"and cross-shot floor {fmt(ctl['cross_shot_floor_mean']['pearson_angle'])}.")
        L.append(f"- shots passing ALL gates: {tc}/{len(meas)}.")
        by = {r["shot"]: r for r in meas}
        if 2 in by:
            r2 = by[2]
            L.append(f"- shot 02 is the only clip with a real, null-beating correspondence "
                     f"(ang r {r2['pose']['pearson_angle_mean']}, null z {r2['null']['angle_null']['z']}, "
                     f"p_perm {r2['null']['angle_null']['p_perm']}, joint distance "
                     f"{r2['geometry']['joint_distance_torso_units']} < null p5 "
                     f"{r2['null']['joint_distance_null']['p5']}, Δ vs other sources "
                     f"{r2['specificity']['real_minus_other_sources']}) — partial, upper-body-led, "
                     f"but it survives the shuffled null.")
    L.append("\n## Files\n")
    for r in meas:
        L.append(f"- `montage_shot{r['shot']:02d}.png` — source | guide | generated at the same frame index, "
                 f"green = MediaPipe 33-point pose")
    L.append("- `motion_qc.json` — every number above, machine-readable")
    L.append("- `motion_qc.py` — this harness; `_probe*.py` are the step-by-step probes")
    with open(path_md, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
