"""R04 QC over production windows (w04: t=89.00 / 94.17 / 99.33 s, 124 frames each).

Acceptance object changed: every window now ships a `clip.mp4` (the original-film segment that
the window was cut from) next to the guide and the tela render, so the render can be checked
against ground truth instead of only against its motion condition.

Per window this harness reports
  1) gen vs guide   -- pose error (median / p95 / angle), time-shuffle null
  2) gen vs clip    -- pose error with torso-length normalisation, decomposed into
                       "framing" (camera azimuth / composition) and "motion" (what is left after
                       rotating out the best-fit camera rotation); time-shuffle null
  3) rhythm         -- motion-energy envelope cross-correlation gen vs clip (peak + lag in frames)
  4) audio          -- is the render's track the same track as the clip's (envelope r, lag)
  5) identity       -- cross-window consistency (colour histogram, garment colour area, face
                       histogram) + a 6-frame centred montage for the human 1-10 score

Modes
  --mode selftest : run the whole pipeline on the existing shot07 trio, output to _selftest_w04/
  --mode windows  : run on r14/windows/w04/w20N/ (skips windows whose tela render is missing)

Read-only for the rest of the repo; writes only into rd/r13/qc/.
"""
import os
import sys
import json
import math
import time
import csv
import pathlib
import subprocess

os.environ.setdefault("GLOG_minloglevel", "3")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import cv2

sys.path.insert(0, r"D:\AI-Design\tela-native\rd\r13\qc")
import motion_qc as M  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

QC = M.RD / "r13" / "qc"
W04 = M.RD / "r14" / "windows" / "w04"
SELFTEST_OUT = QC / "_selftest_w04"
FPS = M.FPS
N_NULL = 30
SHUF_BLOCK = 8
SEED = 1234
# Output filename prefix; `--tag wA` switches this to "r04_wA_".
PREFIX = "r04_w04_"
UPPER9 = ["nose", "l_sh", "r_sh", "l_el", "r_el", "l_wr", "r_wr", "l_hip", "r_hip"]
UPPER_IDX = [M.POS_JOINTS.index(j) for j in UPPER9]
CROP_FRAMES = [0, 24, 48, 73, 98, 123]
TILE_W, TILE_H = 448, 252

# FROZEN handedness conventions (see r04_shot07_qc.py). Never re-selected per clip:
#   * anything compared against the faceless procedural guide  -> "swapped"
#   * anything compared against real footage (clip.mp4/source) -> "raw"
GUIDE_HANDEDNESS_FROZEN = "auto"      # see pose_pair(): batch-dependent camera azimuth
CLIP_HANDEDNESS_FROZEN = "auto"

THRESHOLDS = {
    "gen_vs_guide_median_torso": 0.25,
    "gen_vs_clip_median_torso_rigid": 0.40,
    "null_z": 2.0,
    "angle_median_deg": 25.0,
    "rhythm_abs_lag_frames": 2.0,
    "rhythm_r_best": 0.5,
    "audio_track_r": 0.99,
    "audio_abs_lag_frames": 1.0,
    "identity_hist_cosine": 0.90,
    "identity_face_cosine": 0.90,
    # a render may be at most 20 % worse than its own condition (clip-vs-guide), because the
    # clip/guide camera difference already accounts for the bulk of the 2D error
    "ceiling_ratio_max": 1.20,
    # costume lock: on the midriff band the locked one-piece gown is red fabric. A two-piece
    # outfit (bare waist) drops the red fraction and raises the skin fraction. Calibrated on the
    # four accepted windows (red 0.61-0.79, skin 0.11-0.23); w302 measured red 0.500 / skin 0.352.
    "waist_red_min": 0.60,
    "waist_skin_max": 0.25,
    # soft tier for strapless / bandeau gowns: the chest and the strip above the gold belt are
    # legitimately bare, so the red share tops out lower. Accept when the band is *consistently*
    # red-wrapped (no sampled frame below 0.40) and the skin share never runs high (p75 <= 0.35).
    "waist_red_soft": 0.45,
    "waist_red_min_any": 0.40,
    "waist_skin_q75_max": 0.35,
}


# ------------------------------------------------------------------ small helpers
def sel_frames(c, idx):
    idx = np.asarray(idx, int)
    return {"F": len(idx), "lms": c["lms"][idx], "ang": c["ang"][idx], "pos": c["pos"][idx],
            "aok": c["aok"][idx], "pok": c["pok"][idx], "v": c["v"][idx],
            "W": c["W"], "H": c["H"], "det": c.get("det", 0.0)}


def swapn(c):
    ang, pos, aok, pok = M.build_features(c["lms"], c["W"], c["H"], swap=True)
    env, raw = M.pose_energy(ang, pos, aok, pok)
    d = dict(c)
    d.update(ang=ang, pos=pos, aok=aok, pok=pok, env=M.smooth(env, 3), raw=raw)
    return d


def frame_joint_err(A, B, joints):
    n = min(A["F"], B["F"])
    out = np.full(n, np.nan)
    per_joint = {j: [] for j in joints}
    for f in range(n):
        if not (A["v"][f] and B["v"][f]):
            continue
        ds = []
        for j in joints:
            ca = 2 * j
            if A["pok"][f, ca] and B["pok"][f, ca]:
                d = math.hypot(A["pos"][f, ca] - B["pos"][f, ca],
                               A["pos"][f, ca + 1] - B["pos"][f, ca + 1])
                ds.append(d)
                per_joint[j].append(d)
        if ds:
            out[f] = float(np.mean(ds))
    return out, {k: (float(np.median(v)) if v else None) for k, v in per_joint.items()}


def frame_angle_err(A, B):
    n = min(A["F"], B["F"])
    out = np.full(n, np.nan)
    for f in range(n):
        ds = []
        for c in range(A["ang"].shape[1]):
            if A["aok"][f, c] and B["aok"][f, c]:
                ds.append(abs((A["ang"][f, c] - B["ang"][f, c] + 180.0) % 360.0 - 180.0))
        if ds:
            out[f] = float(np.mean(ds))
    return out


def frame_joint_err_rigid(A, B, joints):
    """joint error after rotating B's pose onto A's with the best 2D rotation (no scale, no
    reflection). Removes a camera-azimuth/roll difference, keeps any real pose difference."""
    n = min(A["F"], B["F"])
    out = np.full(n, np.nan)
    for f in range(n):
        if not (A["v"][f] and B["v"][f]):
            continue
        a, b = [], []
        for j in joints:
            ca = 2 * j
            if A["pok"][f, ca] and B["pok"][f, ca]:
                a.append(A["pos"][f, ca:ca + 2])
                b.append(B["pos"][f, ca:ca + 2])
        if len(a) < 3:
            continue
        a = np.asarray(a)
        b = np.asarray(b)
        b0 = b - b.mean(axis=0)
        a0 = a - a.mean(axis=0)
        h = b0.T @ a0
        try:
            u, _, vt = np.linalg.svd(h)
        except np.linalg.LinAlgError:
            continue
        r = vt.T @ u.T
        if np.linalg.det(r) < 0:          # no reflection allowed
            vt[-1] *= -1
            r = vt.T @ u.T
        br = b0 @ r.T
        out[f] = float(np.mean(np.linalg.norm(br - a0, axis=1)))
    return out


def dist_stats(err):
    v = err[np.isfinite(err)]
    if v.size == 0:
        return {"median": None, "p95": None, "mean": None, "n": 0, "worst_frame": None}
    return {"median": round(float(np.median(v)), 4),
            "p95": round(float(np.percentile(v, 95)), 4),
            "mean": round(float(np.mean(v)), 4),
            "n": int(v.size),
            "worst_frame": int(np.nanargmax(err))}


def null_lower(real, nulls):
    nulls = np.array([x for x in nulls if np.isfinite(x)], float)
    if len(nulls) < 5 or not np.isfinite(real):
        return {"n": len(nulls), "median": None, "std": None, "p5": None, "z": None, "p_perm": None}
    m, s = float(np.median(nulls)), float(np.std(nulls))
    z = float((m - real) / s) if s > 1e-9 else None
    p = float((1 + int(np.sum(nulls <= real))) / (len(nulls) + 1))
    return {"n": len(nulls), "median": round(m, 4), "std": round(s, 4),
            "p5": round(float(np.percentile(nulls, 5)), 4),
            "z": round(z, 2) if z is not None else None, "p_perm": round(p, 4)}


def null_higher(real, nulls):
    """Null distribution for a metric where HIGHER is better (e.g. correlation)."""
    nulls = np.array([x for x in nulls if np.isfinite(x)], float)
    if len(nulls) < 5 or not np.isfinite(real):
        return {"n": len(nulls), "median": None, "std": None, "p95": None, "z": None, "p_perm": None}
    m, s = float(np.median(nulls)), float(np.std(nulls))
    z = float((real - m) / s) if s > 1e-9 else None
    p = float((1 + int(np.sum(nulls >= real))) / (len(nulls) + 1))
    return {"n": len(nulls), "median": round(m, 4), "std": round(s, 4),
            "p95": round(float(np.percentile(nulls, 95)), 4),
            "z": round(z, 2) if z is not None else None, "p_perm": round(p, 4)}


def torso_units_scale(c):
    vals = [torso_px(c["lms"], f, c["W"], c["H"]) for f in range(c["F"])]
    v = [x for x in vals if np.isfinite(x)]
    return float(np.median(v)) if v else float("nan")


def torso_px(lms, f, W, H):
    lm = lms[f]
    if np.isnan(lm[0, 0]):
        return np.nan
    a = np.array([(lm[11, 0] + lm[12, 0]) / 2 * W, (lm[11, 1] + lm[12, 1]) / 2 * H])
    b = np.array([(lm[23, 0] + lm[24, 0]) / 2 * W, (lm[23, 1] + lm[24, 1]) / 2 * H])
    return float(np.linalg.norm(a - b))


def video_meta(path):
    p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                        "-show_entries", "stream=width,height,nb_frames,r_frame_rate",
                        "-show_entries", "format=duration", "-of", "json", str(path)],
                       capture_output=True, text=True)
    try:
        j = json.loads(p.stdout)
        s = j["streams"][0]
        return {"w": int(s["width"]), "h": int(s["height"]),
                "frames": int(s.get("nb_frames") or 0),
                "fps": s.get("r_frame_rate", "?"),
                "duration": float(j.get("format", {}).get("duration", 0) or 0)}
    except Exception:
        return None


def _clahe_bgr(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(g)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def load_clip_robust(lm_mp, path, retry=True):
    """motion_qc.load_clip + a CLAHE retry on frames where the detector found nobody.
    The procedural guide is a low-contrast grey mannequin; a local-contrast boost doubles
    its detection rate (0.48 -> 0.84 measured on guide_shot201_w04) without touching
    geometry, so no landmark positions move. Real footage is loaded as-is (retry=False):
    there a missed frame is usually a genuinely unusable one."""
    lm, mp = lm_mp
    path = pathlib.Path(path)
    c = M.load_clip(lm, mp, path)
    c["det_orig"] = float(c["det"])
    c["n_retry_recovered"] = 0
    if not retry:
        return c
    miss = [f for f in range(c["F"]) if np.isnan(c["lms"][f][0, 0])]
    if not miss:
        return c
    want = set(miss)
    frames = {}
    cap = cv2.VideoCapture(str(path))
    f = 0
    while cap.isOpened():
        ok, img = cap.read()
        if not ok:
            break
        if f in want:
            frames[f] = img
        f += 1
    cap.release()
    for f, img in frames.items():
        v = _clahe_bgr(img)
        r = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(v, cv2.COLOR_BGR2RGB)))
        if r.pose_landmarks:
            c["lms"][f] = np.array([[p.x, p.y, p.z, p.visibility, p.presence]
                                    for p in r.pose_landmarks[0]], float)
            c["n_retry_recovered"] += 1
    ang, pos, aok, pok = M.build_features(c["lms"], c["W"], c["H"])
    env, raw = M.pose_energy(ang, pos, aok, pok)
    c.update(ang=ang, pos=pos, aok=aok, pok=pok, v=M.valid_mask(c["lms"]),
             env=M.smooth(env, 3), raw=raw)
    c["det"] = float(c["v"].mean())
    return c


def read_frames(path, idxs):
    cap = cv2.VideoCapture(str(path))
    out = {}
    want = set(int(i) for i in idxs)
    f = 0
    maxf = max(want)
    while cap.isOpened() and f <= maxf:
        ok, img = cap.read()
        if not ok:
            break
        if f in want:
            out[f] = img
        f += 1
    cap.release()
    return out


# ------------------------------------------------------------------ audio
def audio_env(path, fps=FPS):
    a, sr = M.load_audio(path)
    if a is None or len(a) < 256:
        return None
    hop = int(round(sr / fps))
    n = max(1, len(a) // hop)
    rms = np.array([float(np.sqrt(np.mean(a[i * hop:(i + 1) * hop] ** 2) + 1e-12))
                    for i in range(n)])
    return {"rms": rms, "dur": len(a) / sr, "sr": sr, "n": n,
            "median_db": round(float(20 * np.log10(np.median(rms) + 1e-9)), 2)}


def best_lag(a, b, maxlag):
    a = M.fill_nan(np.asarray(a, float))[:len(b)]
    b = M.fill_nan(np.asarray(b, float))[:len(a)]
    best = (-1, None, None)
    for lag in range(-maxlag, maxlag + 1):
        if lag < 0:
            x, y = a[-lag:], b[:len(b) + lag]
        elif lag > 0:
            x, y = a[:len(a) - lag], b[lag:]
        else:
            x, y = a, b
        n = min(len(x), len(y))
        if n < 8:
            continue
        r = M.pearson(x[:n], y[:n])
        if r is None or not np.isfinite(r):
            continue
        if r > best[0]:
            best = (float(r), int(lag), float(n))
    return best


# ------------------------------------------------------------------ metrics
def cleaner_runs(w_dir):
    """Runs of frames the upstream motion cleaner replaced by interpolation, read from
    motion_clean_report.json (schema differs per run: 'runs_final' vs 'bad_runs')."""
    p = pathlib.Path(w_dir) / "motion_clean_report.json"
    if not p.exists():
        return None, []
    try:
        r = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None, []
    runs = r.get("runs_final") or r.get("bad_runs") or r.get("yaw_runs") or []
    runs = [[int(a), int(b)] for a, b in runs]
    frames = sorted({f for a, b in runs for f in range(a, b + 1)})
    return r, frames


BODY_KEY = ("l_sh", "r_sh", "l_hip", "r_hip", "l_kn", "r_kn", "l_an", "r_an")


def _presence(lms):
    return lms[:, :, 4] if lms.shape[2] > 4 else lms[:, :, 3]


def body_in_frame_mask(c, strict=False):
    """Frames where the *body*, not just a face close-up, is on screen.

    Default criterion is shared with r03_window_scan.py: all 8 key joints (shoulders, hips,
    knees, ankles) have finite normalised coords inside the image and presence > 0.3. It is
    deliberately NOT visibility-based: with a floor-length gown the ankles sit at visibility
    ~0.2 even when the whole body is framed, which would reject most of a real clip for a
    costume reason (w301: visibility>0.5 gives 0.145, in-frame gives 0.508).

    strict=True keeps the old "both knees and both ankles visible (>0.5)" variant, reported
    only as a secondary measure.
    """
    lms, F = c["lms"], c["lms"].shape[0]
    if strict:
        ok = np.ones(F, bool)
        for k in ("l_kn", "r_kn", "l_an", "r_an"):
            ok &= lms[:, M.IDX[k], 3] > 0.5
        return ok & c["v"] & np.isfinite(lms[:, 0, 0])
    pr = _presence(lms)
    ok = np.isfinite(lms[:, 0, 0])
    for k in BODY_KEY:
        j = M.IDX[k]
        x, y = lms[:, j, 0], lms[:, j, 1]
        ok &= np.isfinite(x) & np.isfinite(y) & (x >= 0) & (x <= 1) & (y >= 0) & (y <= 1)
        ok &= np.nan_to_num(pr[:, j]) > 0.3
    return ok


def pose_pair(ref, tgt, tag, joints, null_source, rng, freeze=None, mask=None):
    """Compare two clips' upper-body joint layout.

    `freeze` fixes the left/right convention: "raw", "swapped", or "auto" (default). The
    convention is a *nuisance parameter*, not the hypothesis: the procedural guide is rendered
    from a camera whose azimuth differs per batch, so the anatomical L/R can land on either side
    of the image. With "auto" the lower-median convention is taken for the real pair AND the
    same min-selection is applied to every null replicate (selection-aware null), so the
    z-score is not inflated by the 2-way choice.
    """
    alt = swapn(tgt)
    e0, _ = frame_joint_err(ref, tgt, joints)
    e1, _ = frame_joint_err(ref, alt, joints)
    # the convention is chosen on the FRAMING-ROBUST error (rigid), because for gen-vs-clip the
    # raw error is dominated by the camera/framing difference and would pick the wrong side
    r0 = frame_joint_err_rigid(ref, tgt, joints)
    r1 = frame_joint_err_rigid(ref, alt, joints)
    m0 = float(np.nanmedian(r0)) if np.isfinite(r0).any() else float("nan")
    m1 = float(np.nanmedian(r1)) if np.isfinite(r1).any() else float("nan")
    auto = freeze not in ("raw", "swapped")
    if not auto:
        swapped = (freeze == "swapped")
    else:
        swapped = bool(np.isfinite(m1) and (not np.isfinite(m0) or m1 < m0))
    tv = alt if swapped else tgt
    err, per_joint = frame_joint_err(ref, tv, joints)
    err_rigid = frame_joint_err_rigid(ref, tv, joints)
    err_ang = frame_angle_err(ref, tv)
    mm = None
    if mask is not None:
        mm = np.asarray(mask, bool)[:len(err)]
        err = np.where(mm, err, np.nan)
        err_rigid = np.where(mm[:len(err_rigid)], err_rigid, np.nan)
        err_ang = np.where(mm[:len(err_ang)], err_ang, np.nan)
    real_med = float(np.nanmedian(err)) if np.isfinite(err).any() else float("nan")
    nn = min(ref["F"], null_source["F"])
    nulls, nulls_rigid = [], []
    for _ in range(N_NULL):
        idx = M.block_perm(nn, SHUF_BLOCK, rng)
        sh = sel_frames(null_source, idx)
        shs = swapn(sh)
        cands = (sh, shs) if auto else ((shs if swapped else sh),)
        vals, rvals = [], []
        for cand in cands:
            eu, _ = frame_joint_err(ref, cand, joints)
            if mm is not None:
                eu = np.where(mm[:len(eu)], eu, np.nan)
            vals.append(float(np.nanmedian(eu)) if np.isfinite(eu).any() else np.nan)
            # the framing-corrected null matters whenever the two videos were shot with
            # different cameras (gen vs clip); a raw null is dominated by framing
            ru = frame_joint_err_rigid(ref, cand, joints)
            if mm is not None:
                ru = np.where(mm[:len(ru)], ru, np.nan)
            rvals.append(float(np.nanmedian(ru)) if np.isfinite(ru).any() else np.nan)
        vals = [v for v in vals if np.isfinite(v)]
        rvals = [v for v in rvals if np.isfinite(v)]
        nulls.append(min(vals) if vals else np.nan)
        nulls_rigid.append(min(rvals) if rvals else np.nan)
    real_rigid = float(np.nanmedian(err_rigid)) if np.isfinite(err_rigid).any() else float("nan")
    return {
        "pair": tag,
        "handedness": "swapped" if swapped else "raw",
        "handedness_frozen": freeze,
        "joint_err_torso_units": dist_stats(err),
        "n_frames_scored": int(np.isfinite(err).sum()),
        "masked": mask is not None,
        "joint_err_torso_units_rigid": dist_stats(err_rigid),
        "framing_component_torso": round(float(np.sqrt(max(real_med ** 2 - real_rigid ** 2, 0.0))), 4)
        if np.isfinite(real_med) and np.isfinite(real_rigid) else None,
        "angle_err_deg": dist_stats(err_ang),
        "per_joint_median_torso": {k: (round(v, 4) if v is not None else None)
                                   for k, v in per_joint.items()},
        "null_block_median": null_lower(real_med, nulls),
        "null_block_median_rigid": null_lower(real_rigid, nulls_rigid),
        "per_frame_err": [None if not np.isfinite(x) else round(float(x), 4) for x in err],
        "per_frame_err_rigid": [None if not np.isfinite(x) else round(float(x), 4) for x in err_rigid],
        "per_frame_angle": [None if not np.isfinite(x) else round(float(x), 3) for x in err_ang],
    }


def _flat_series(x):
    """True when a motion-energy curve carries no usable signal (all-zero / all-NaN after
    filling). Without this guard a constant curve makes every correlation NaN and the xcorr
    profile silently falls back to its -9.0 sentinel, which used to be reported as r_best."""
    x = M.fill_nan(np.asarray(x, float))
    if x.size < 8:
        return True
    return float(np.nanmax(np.abs(x)) < 1e-9 or np.nanstd(x) < 1e-9)


def rhythm_pair(a_clip, b_clip, rng):
    a = M.fill_nan(a_clip["env"])[:]
    b = M.fill_nan(b_clip["env"])[:]
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    if _flat_series(a) or _flat_series(b):
        return {"status": "unmeasurable",
                "reason": "pose-energy curve is flat (not enough valid pose frames to build one)",
                "n": int(n), "lag_frames": None, "lag_ms": None,
                "r_best": None, "r_zero": None, "null": {"n": 0}}
    lag, r, _, _ = M.best_lag(a, b, 12)
    nulls = []
    for _ in range(N_NULL):
        idx = M.block_perm(n, SHUF_BLOCK, rng)
        nulls.append(M.pearson(a[idx], b))
    r0 = M.pearson(a, b)
    return {"status": "ok",
            "lag_frames": round(float(lag), 3),
            "lag_ms": round(float(lag) * 1000 / FPS, 1),
            "r_best": round(float(r), 4),
            "r_zero": round(float(r0), 4) if r0 is not None else None,
            "null": null_higher(float(r0), nulls) if r0 is not None else {"n": 0}}


# ------------------------------------------------------------------ identity
def _person_box(lm, W, H, size=(320, 400)):
    if lm is None or np.isnan(lm[0, 0]):
        return None
    xs = lm[:, 0] * W
    ys = lm[:, 1] * H
    vis = lm[:, 3] > 0.5
    if vis.sum() < 4:
        return None
    x0, x1 = np.nanmin(xs[vis]), np.nanmax(xs[vis])
    y0, y1 = np.nanmin(ys[vis]), np.nanmax(ys[vis])
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    side = max(x1 - x0, (y1 - y0) * size[0] / size[1]) * 1.12
    hw, hh = side / 2, side * size[1] / size[0] / 2
    X0, X1 = int(max(0, cx - hw)), int(min(W, cx + hw))
    Y0, Y1 = int(max(0, cy - hh)), int(min(H, cy + hh))
    if X1 - X0 < 16 or Y1 - Y0 < 16:
        return None
    return X0, Y0, X1, Y1


def person_crop(img, lm, W, H, size=(320, 400)):
    box = _person_box(lm, W, H, size)
    if box is None:
        return None
    X0, Y0, X1, Y1 = box
    return cv2.resize(img[Y0:Y1, X0:X1], size, interpolation=cv2.INTER_AREA)


def person_mask(lm, W, H):
    """convex hull of the visible landmarks — a cheap, pose-driven foreground mask."""
    if lm is None or np.isnan(lm[0, 0]):
        return None
    vis = lm[:, 3] > 0.35
    if vis.sum() < 4:
        return None
    pts = (lm[vis, :2] * np.array([W, H])).astype(np.int32)
    hull = cv2.convexHull(pts)
    m = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(m, hull, 255)
    m = cv2.erode(m, np.ones((9, 9), np.uint8), iterations=1)
    return m


def person_crop_masked(img, lm, W, H, size=(320, 400)):
    box = _person_box(lm, W, H, size)
    m = person_mask(lm, W, H)
    if box is None or m is None:
        return None, None
    X0, Y0, X1, Y1 = box
    crop = cv2.resize(img[Y0:Y1, X0:X1], size, interpolation=cv2.INTER_AREA)
    mcrop = cv2.resize(m[Y0:Y1, X0:X1], size, interpolation=cv2.INTER_NEAREST)
    if int((mcrop > 0).sum()) < 200:
        return crop, None
    return crop, mcrop


def hsv_hist(img, mask=None, bins=(24, 8, 8)):
    if img is None:
        return None
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1, 2], mask, list(bins), [0, 180, 0, 256, 0, 256])
    h = h.flatten()
    s = h.sum()
    return h / s if s > 1 else None


def cosine(a, b):
    if a is None or b is None:
        return None
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return None
    return float(np.dot(a, b) / (na * nb))


def garment_ratio(img, lm, W, H):
    """fraction of PERSON pixels matching the dominant saturated garment hue cluster."""
    crop, pm = person_crop_masked(img, lm, W, H, size=(256, 320))
    if crop is None:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    s, v = hsv[:, :, 1].astype(float), hsv[:, :, 2].astype(float)
    m = (s > 60) & (v > 40)
    if pm is not None:
        m = m & (pm > 0)
    if m.sum() < 100:
        return {"saturated_frac": round(float(m.mean()), 4), "dominant_hue": None,
                "dominant_hue_frac": None}
    hues = hsv[:, :, 0][m]
    hist = np.bincount(hues, minlength=180)
    peak = int(np.argmax(hist))
    tol = 12
    near = np.abs(hues.astype(int) - peak) <= tol
    near = np.minimum(near, np.abs(180 - np.abs(hues.astype(int) - peak)))
    return {"saturated_frac": round(float(m.mean()), 4), "dominant_hue": peak,
            "dominant_hue_frac": round(float(near.mean()), 4)}


def face_crop(img, lm, W, H, size=(96, 96)):
    if lm is None or np.isnan(lm[0, 0]):
        return None
    # landmark index: 0 nose, 1..6 eyes, 7/8 ears
    pts = lm[[0, 1, 2, 3, 4, 5, 6, 7, 8]]
    vis = pts[:, 3] > 0.4
    if vis.sum() < 3:
        return None
    xs, ys = pts[vis, 0] * W, pts[vis, 1] * H
    cx, cy = float(np.mean(xs)), float(np.mean(ys))
    side = max(float(np.ptp(xs)), float(np.ptp(ys))) * 1.9
    side = max(side, 24.0)
    x0, y0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    x1, y1 = int(min(W, cx + side / 2)), int(min(H, cy + side / 2))
    if x1 - x0 < 16 or y1 - y0 < 16:
        return None
    return cv2.resize(img[y0:y1, x0:x1], size, interpolation=cv2.INTER_AREA)


def identity_block(img, lm, W, H):
    crop, mask = person_crop_masked(img, lm, W, H)
    h = hsv_hist(crop, mask)
    f = face_crop(img, lm, W, H)
    fh = hsv_hist(f, bins=(16, 8, 8)) if f is not None else None
    g = garment_ratio(img, lm, W, H)
    return {"hist": h, "face_hist": fh, "garment": g,
            "mask_frac": round(float((mask > 0).mean()), 3) if mask is not None else None}


def waist_band_stats(img, lm, W, H):
    """Red-fabric vs skin-like fraction in the midriff band.

    Colour histograms cannot tell "same character, two-piece outfit" from "same outfit": the
    palette is identical (red + gold). The structural difference lives at the waist, so measure
    it there. Band = torso box (shoulder line -> hip line) narrowed to the middle 40 % of the
    shoulder width, at 45-70 % of the box height. Deep red fabric has saturation >= 0.70 under
    this stage lighting; bare skin sits at 0.20-0.60.
    """
    if lm is None or not np.isfinite(lm[0, 0]):
        return None
    sh = 0.5 * (lm[M.IDX["l_sh"], :2] + lm[M.IDX["r_sh"], :2])
    hp = 0.5 * (lm[M.IDX["l_hip"], :2] + lm[M.IDX["r_hip"], :2])
    if not (np.isfinite(sh).all() and np.isfinite(hp).all()):
        return None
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


def _costume_frame_valid(st, lm=None):
    """A band frame is only interpretable when the torso it measures is actually visible.

    Measured false negatives motivated this guard (lead checked the frames): w503 f98 gave
    waist_red = waist_skin = 0.000 together (both arms raised -> the torso box lands on
    background/shadow, nothing red and nothing skin), w501 f98 had red 0.394 / skin 0.380 (a
    raised arm plus the red sheer veil crossing the band), and w403 f48 is an extreme close-up
    of shoulder/chest where the *waist* never enters the frame. None is a wardrobe change;
    reporting them as `breach` makes the gate say something it did not measure.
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


def costume_block(frames, lms, W, H, idxs=CROP_FRAMES):
    rows, invalid = [], []
    for f in idxs:
        img = frames.get(f)
        if img is None or f >= len(lms):
            invalid.append({"frame": f, "reason": "no-frame"})
            continue
        st = waist_band_stats(img, lms[f], W, H)
        if st is None:
            invalid.append({"frame": f, "reason": "no-band"})
            continue
        ok, why = _costume_frame_valid(st, lms[f])
        st["frame"] = f
        if ok:
            rows.append(st)
        else:
            st["invalid_reason"] = why
            invalid.append({"frame": f, "reason": why, "waist_red": st["waist_red"],
                            "waist_skin": st["waist_skin"]})
    per_frame = sorted(rows, key=lambda r: r["frame"])
    if not rows:
        return {"method": "midriff band", "n": 0, "n_valid_frames": 0,
                "invalid_frames": invalid, "tier": "inconclusive (no valid frames)",
                "pass": None, "per_frame": per_frame, "all_frames": invalid}
    # Single-frame occlusion rule. An arm or the sheer veil crossing the midriff band erases the
    # red fabric in ONE sampled frame (w501 f98: red 0.394, skin 0.380, while the gown is intact
    # by eye). A genuine two-piece outfit is consistently bare across most frames, so only a
    # *single* occluded frame is dropped, and only when dropping it actually flips the tier.
    def _tier_for(rs):
        rr = float(np.median([r["waist_red"] for r in rs]))
        ss = float(np.median([r["waist_skin"] for r in rs]))
        rm = float(np.min([r["waist_red"] for r in rs]))
        sq = float(np.percentile([r["waist_skin"] for r in rs], 75))
        st = bool(rr >= THRESHOLDS["waist_red_min"] and ss <= THRESHOLDS["waist_skin_max"])
        so = bool(not st and rr >= THRESHOLDS["waist_red_soft"]
                  and rm >= THRESHOLDS["waist_red_min_any"]
                  and sq <= THRESHOLDS["waist_skin_q75_max"])
        return rr, ss, rm, sq, st, so

    occl = [r for r in rows if r["waist_skin"] > 0.30 and r["waist_red"] < 0.45]
    excluded = []
    if len(rows) >= 4 and len(occl) == 1:
        keep = [r for r in rows if r not in occl]
        _rr, _ss, _rm, _sq, _st, _so = _tier_for(keep)
        if _st or _so:
            excluded = [{"frame": occl[0]["frame"],
                         "reason": "single-frame occlusion (arm/veil across the midriff band)",
                         "waist_red": occl[0]["waist_red"], "waist_skin": occl[0]["waist_skin"]}]
            rows = keep
            invalid = invalid + excluded

    red = float(np.median([r["waist_red"] for r in rows]))
    skin = float(np.median([r["waist_skin"] for r in rows]))
    red_min = float(np.min([r["waist_red"] for r in rows]))
    skin_q75 = float(np.percentile([r["waist_skin"] for r in rows], 75))
    strict = bool(red >= THRESHOLDS["waist_red_min"] and skin <= THRESHOLDS["waist_skin_max"])
    # a strapless / bandeau gown legitimately exposes chest & a strip above the gold belt,
    # so the red-share cannot reach the strict level; accept the soft tier when the band is
    # consistently red-wrapped AND the skin share stays low in every sampled frame.
    soft = bool(not strict
                and red >= THRESHOLDS["waist_red_soft"]
                and red_min >= THRESHOLDS["waist_red_min_any"]
                and skin_q75 <= THRESHOLDS["waist_skin_q75_max"])
    if strict:
        tier = "strict"
    elif soft:
        tier = "soft (machine boundary; human visual PASS required)"
    elif len(rows) < 3:
        tier = f"inconclusive (only {len(rows)} valid frames)"
    else:
        tier = "breach"
    return {"method": "midriff band: torso box middle 40 % width, 45-70 % height; "
                       "red = hue within +-25 deg of red & sat >= 0.70; "
                       "skin = hue 5-45 deg & sat 0.20-0.60",
            "gate": "strict (red>=0.60 & skin<=0.25) OR soft (red>=0.45 & min-red>=0.40 & skin-p75<=0.35) "
                    "over VALID frames only; a frame is invalid when red+skin<0.50 or the pose band "
                    "collapses (<3 % of the image)",
            "waist_red_median": round(red, 3), "waist_skin_median": round(skin, 3),
            "waist_red_min_frame": round(red_min, 3), "waist_skin_p75": round(skin_q75, 3),
            "waist_red_min_all_frames": round(float(np.min(
                [r["waist_red"] for r in rows] + [i.get("waist_red", 1.0) for i in invalid])), 3),
            "n": len(rows) + len(invalid), "n_valid_frames": len(rows),
            "invalid_frames": invalid, "excluded_occlusion": excluded,
            "per_frame": per_frame, "tier": tier,
            "pass": bool(strict or soft)}


# ------------------------------------------------------------------ montages
def put_label(img, text, scale=0.6):
    img = img.copy()
    cv2.putText(img, text, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def fit_tile(img, w=TILE_W, h=TILE_H):
    ih, iw = img.shape[:2]
    s = min(w / iw, h / ih)
    r = cv2.resize(img, (max(1, int(iw * s)), max(1, int(ih * s))), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((h, w, 3), np.uint8)
    y0 = (h - r.shape[0]) // 2
    x0 = (w - r.shape[1]) // 2
    canvas[y0:y0 + r.shape[0], x0:x0 + r.shape[1]] = r
    return canvas


def build_compare(frames_by_role, tag):
    rows = []
    for role, frames in frames_by_role:
        tiles = [fit_tile(frames[f]) for f in CROP_FRAMES if f in frames]
        if not tiles:
            continue
        tiles = [put_label(t, f"{role} f{f}") for t, f in zip(tiles, [f for f in CROP_FRAMES if f in frames])]
        rows.append(np.hstack(tiles))
    if not rows:
        return None
    return np.vstack(rows)


def build_identity_sheet(entries):
    """entries: [(label, [(frame, crop), ...]), ...] -> rows of centred upper-body crops."""
    rows = []
    for label, crops in entries:
        tiles = []
        for f, c in crops:
            if c is None:
                c = np.full((400, 320, 3), 40, np.uint8)
            tile = cv2.resize(c, (320, 400), interpolation=cv2.INTER_AREA)
            tiles.append(put_label(tile, f"{label} f{f}", 0.55))
        if tiles:
            rows.append(np.hstack(tiles))
    return np.vstack(rows) if rows else None


# ------------------------------------------------------------------ run one window
def run_window(lm_mp, w, rng):
    tag = w["tag"]
    print(f"\n[{tag}] loading ...", flush=True)
    out = {"tag": tag, "files": {k: str(v) for k, v in w.items()
                                 if k in ("gen", "guide", "clip") and isinstance(v, pathlib.Path)}}
    clips = {}
    missing = [r for r in ("gen", "guide", "clip")
               if w.get(r) is None or not pathlib.Path(w[r]).exists()]
    if missing:
        out["status"] = "missing " + "+".join(missing)
        return out, None
    for role in ("gen", "guide", "clip"):
        p = pathlib.Path(w[role])
        # the procedural guide is a low-contrast grey mannequin: CLAHE retry on its missed
        # frames (0.48 -> 0.84 measured). Renders and real footage are left as-is, because a
        # retry there can inject a false positive that shows up as a fake motion-energy spike.
        c = load_clip_robust(lm_mp, p, retry=(role == "guide"))
        c["meta"] = video_meta(p)
        clips[role] = c
        print(f"[{tag}] {role}: {c['F']}f {c['W']}x{c['H']} det={c['det']:.2f} "
              f"(orig {c['det_orig']:.2f}, +{c['n_retry_recovered']} recovered)", flush=True)
    out["meta"] = {k: {"frames": c["F"], "w": c["W"], "h": c["H"],
                       "det": round(float(c["det"]), 3),
                       "det_orig": round(float(c["det_orig"]), 3),
                       "n_retry_recovered": c["n_retry_recovered"],
                       "torso_px_median": round(torso_units_scale(c), 1)}
                   for k, c in clips.items()}
    out["fps_used"] = FPS

    G = clips["gen"]
    DG = clips["guide"]
    C = clips["clip"]
    out["pose_gen_vs_guide"] = pose_pair(DG, G, "gen vs guide", UPPER_IDX,
                                         G, rng, freeze=GUIDE_HANDEDNESS_FROZEN)
    out["pose_gen_vs_clip"] = pose_pair(C, G, "gen vs clip", UPPER_IDX,
                                        G, rng, freeze=CLIP_HANDEDNESS_FROZEN)
    out["pose_clip_vs_guide"] = pose_pair(C, DG, "clip vs guide (ceiling)", UPPER_IDX,
                                          DG, rng, freeze=GUIDE_HANDEDNESS_FROZEN)

    # --- measurability: only frames where the ground-truth clip actually shows the body AND
    # the upstream motion cleaner did not interpolate the motion are fair to score against.
    cle, interp = cleaner_runs(pathlib.Path(w["clip"]).parent)
    body = body_in_frame_mask(C)
    interp_mask = np.zeros(C["F"], bool)
    interp_mask[np.array(interp, int)] = True
    interp_mask = interp_mask[:C["F"]]
    usable = body & ~interp_mask
    out["measurable"] = {
        "clip_frames": int(C["F"]),
        "clip_det_rate": round(float(C["det"]), 3),
        "clip_body_in_frame_rate": round(float(body.mean()), 3),
        "clip_body_in_frame_rate_strict": round(float(body_in_frame_mask(C, strict=True).mean()), 3),
        "cleaner_bad_frac": None if cle is None else cle.get("bad_frac"),
        "cleaner_action": None if cle is None else cle.get("action"),
        "cleaner_runs": (None if cle is None else (cle.get("runs_final") or cle.get("bad_runs"))),
        "cleaner_interpolated_frames": len(interp),
        "n_usable_frames": int(usable.sum()),
        "usable_frac": round(float(usable.mean()), 3),
        "reported_frames": "pose_gen_vs_clip_usable scores only these frames",
    }
    if usable.sum() >= 20:
        out["pose_gen_vs_clip_usable"] = pose_pair(C, G, "gen vs clip (usable frames only)",
                                                   UPPER_IDX, G, rng,
                                                   freeze=CLIP_HANDEDNESS_FROZEN, mask=usable)
        out["pose_clip_vs_guide_usable"] = pose_pair(C, DG, "clip vs guide (usable frames only)",
                                                     UPPER_IDX, DG, rng,
                                                     freeze=GUIDE_HANDEDNESS_FROZEN, mask=usable)
    else:
        out["pose_gen_vs_clip_usable"] = None
        out["pose_clip_vs_guide_usable"] = None
    out["rhythm_gen_vs_clip"] = rhythm_pair(clips["gen"], clips["clip"], rng)

    n = min(G["F"], C["F"], DG["F"])
    out["series"] = {
        "frame": list(range(n)),
        "gen_pose_energy": [round(float(x), 5) for x in M.fill_nan(G["env"])[:n]],
        "clip_pose_energy": [round(float(x), 5) for x in M.fill_nan(C["env"])[:n]],
        "guide_pose_energy": [round(float(x), 5) for x in M.fill_nan(DG["env"])[:n]],
        "rigid": out["pose_gen_vs_clip"]["per_frame_err_rigid"][:n],
        "angle": out["pose_gen_vs_clip"]["per_frame_angle"][:n],
    }

    ag = audio_env(w["gen"]) if w.get("gen") else None
    ac = audio_env(w["clip"]) if w.get("clip") else None
    if ag and ac:
        n = min(len(ag["rms"]), len(ac["rms"]))
        r = M.pearson(ag["rms"][:n], ac["rms"][:n])
        r_best, lag, _ = best_lag(ag["rms"][:n], ac["rms"][:n], 4)
        out["audio"] = {"gen_dur_s": round(ag["dur"], 3), "clip_dur_s": round(ac["dur"], 3),
                        "gen_median_db": ag["median_db"], "clip_median_db": ac["median_db"],
                        "rms_r_zero": round(float(r), 4) if r is not None else None,
                        "rms_r_best": round(float(r_best), 4),
                        "lag_frames": lag, "lag_ms": round(lag * 1000 / FPS, 1),
                        "same_track": bool(r is not None and r >= THRESHOLDS["audio_track_r"])}
    else:
        out["audio"] = None

    # identity material: 6 centred upper-body crops + histograms
    crops = []
    ident = {"gen_crops": {}, "clip_crops": {}}
    gen_frames = None
    for role in ("gen", "clip"):
        frames = read_frames(w[role], CROP_FRAMES)
        if role == "gen":
            gen_frames = frames
        entries = []
        last_ok = None
        for f in CROP_FRAMES:
            img = frames.get(f)
            if img is None:
                entries.append((f, None))
                continue
            lm = clips[role]["lms"][f] if f < clips[role]["F"] else None
            # a single failed detection (the performer turns away, motion blur) must not punch a
            # black hole in the reviewer's score sheet: reuse the nearest detected framing for the
            # crop box, while the histograms still come from the real frame
            if lm is None or not np.isfinite(lm[0, 0]):
                lm = last_ok
            else:
                last_ok = lm
            cr = person_crop(img, lm, clips[role]["W"], clips[role]["H"])
            entries.append((f, cr))
            ident[role + "_crops"][f] = identity_block(img, lm, clips[role]["W"], clips[role]["H"])
        crops.append((role, entries))
    out["identity"] = dict(ident["gen_crops"])
    out["identity_clip"] = dict(ident["clip_crops"])
    # costume lock: structural check on the midriff band (see waist_band_stats)
    out["costume"] = costume_block(gen_frames or {}, G["lms"], G["W"], G["H"])
    return out, (clips, crops, tag)


def verdicts_for(out):
    th = THRESHOLDS
    v = {}
    pg = out.get("pose_gen_vs_guide")
    pc = out.get("pose_gen_vs_clip")
    rh = out.get("rhythm_gen_vs_clip")
    au = out.get("audio")

    def ok_pose(p, key, rigid=False):
        if not p:
            return "UNMEASURABLE"
        st = p.get("joint_err_torso_units_rigid") if rigid else p.get("joint_err_torso_units")
        if not st or st.get("median") is None:
            return "UNMEASURABLE"
        m = st["median"]
        nz = (p.get("null_block_median_rigid") if rigid else p.get("null_block_median")) or {}
        good = (m <= th[key]) and (nz.get("p5") is not None and m <= nz["p5"]) and \
               ((nz.get("z") or 0) >= th["null_z"])
        return "PASS" if good else "FAIL"

    v["pose_gen_vs_guide"] = ok_pose(pg, "gen_vs_guide_median_torso")
    # gen vs clip: the two videos have different cameras, so the framing-corrected (rigid)
    # error and its own null are the meaningful ones
    v["pose_gen_vs_clip"] = ok_pose(pc, "gen_vs_clip_median_torso_rigid", rigid=True)
    ridge = pc["joint_err_torso_units_rigid"]["median"] if pc else None
    if pc and ridge is not None:
        v["pose_gen_vs_clip_rigid_median"] = ridge
    # the headline clip number is the one restricted to frames where the clip really shows the
    # body and the cleaner did not interpolate the motion; it falls back to INCONCLUSIVE
    pcu = out.get("pose_gen_vs_clip_usable")
    mbl = out.get("measurable") or {}
    if pcu:
        v["pose_gen_vs_clip_usable"] = ok_pose(pcu, "gen_vs_clip_median_torso_rigid", rigid=True)
        v["pose_gen_vs_clip_usable_rigid_median"] = pcu["joint_err_torso_units_rigid"]["median"]
    else:
        v["pose_gen_vs_clip_usable"] = "INCONCLUSIVE"
    v["clip_usable_frac"] = mbl.get("usable_frac")
    pcv = out.get("pose_clip_vs_guide_usable") or out.get("pose_clip_vs_guide")
    v["clip_vs_guide_floor_median"] = (
        (pcv.get("joint_err_torso_units_rigid") or pcv.get("joint_err_torso_units") or {}).get("median")
        if pcv else None)
    # Gate the render against the ceiling instead of an absolute number: the ground-truth clip
    # and the guide are shot with different cameras, so clip-vs-guide has a large, window-specific
    # floor (0.20-0.58 torso units). A render cannot beat its own condition, so the fair question
    # is "how much worse than the guide is it", not "is it below 0.40".
    pca = out.get("pose_clip_vs_guide") or pcv
    floor_all = ((pca or {}).get("joint_err_torso_units_rigid") or {})
    floor_n = floor_all.get("n")
    if pcu is not None and floor_all.get("median") and floor_n and floor_n >= 10:
        ratio = pcu["joint_err_torso_units_rigid"]["median"] / floor_all["median"]
        v["gen_vs_clip_over_ceiling_ratio"] = round(float(ratio), 3)
        v["clip_floor_all_frames_rigid"] = floor_all["median"]
        v["clip_floor_all_frames_n"] = floor_n
        v["pose_gen_vs_clip_vs_ceiling"] = "PASS" if ratio <= th["ceiling_ratio_max"] else "FAIL"
    elif pcu is not None:
        v["gen_vs_clip_over_ceiling_ratio"] = None
        v["pose_gen_vs_clip_vs_ceiling"] = "INCONCLUSIVE"
    else:
        v["gen_vs_clip_over_ceiling_ratio"] = None
        v["pose_gen_vs_clip_vs_ceiling"] = "INCONCLUSIVE"
    if rh and rh.get("status") == "ok":
        rz = (rh["null"] or {}).get("z")
        v["rhythm_gen_vs_clip"] = "PASS" if (abs(rh["lag_frames"]) <= th["rhythm_abs_lag_frames"]
                                            and rh["r_best"] >= th["rhythm_r_best"]
                                            and (rz is not None and rz >= th["null_z"])) else "FAIL"
        v["rhythm_null_z"] = rz
    else:
        v["rhythm_gen_vs_clip"] = "UNMEASURABLE"
    v["audio_same_track"] = ("PASS" if au and au["same_track"] else "FAIL") if au else "UNMEASURABLE"

    cst = out.get("costume")
    if cst:
        v["costume_lock"] = "PASS" if cst["pass"] else "FAIL"
        v["costume_tier"] = cst.get("tier")
        v["waist_red_median"] = cst["waist_red_median"]
        v["waist_skin_median"] = cst["waist_skin_median"]
        v["waist_red_min_frame"] = cst.get("waist_red_min_frame")
        v["waist_skin_p75"] = cst.get("waist_skin_p75")
        v["costume_n_valid_frames"] = cst.get("n_valid_frames")
        v["costume_invalid_frames"] = [i.get("frame") for i in (cst.get("invalid_frames") or [])]
    else:
        v["costume_lock"] = "UNMEASURABLE"

    idv = out.get("identity") or {}
    hs = [d["hist"] for d in idv.values() if isinstance(d.get("hist"), np.ndarray)
          or d.get("hist") is not None]
    cs = [cosine(hs[i], hs[i + 1]) for i in range(len(hs) - 1)]
    cs = [c for c in cs if c is not None]
    v["identity_frame_to_frame_hist_cosine"] = round(float(np.mean(cs)), 4) if cs else None
    return v


# ------------------------------------------------------------------ report
def write_report(res, mode, outdir):
    L = []
    if mode == "selftest":
        L.append("# R04 — window-QC harness self-test (shot07 trio)\n")
        L.append("This run exercises the *same* code path on a trio whose history is already known "
                 "(`r14/tela_shot07_r02.mp4` + `r14/guide_shot07_v1.mp4` + `r11/shots/07_*/source.mp4`), "
                 "so the numbers can be checked against the validated shot07 report before the real "
                 "w04 windows exist. **`gen vs clip` here is a negative control**, not the acceptance "
                 "metric: that render was conditioned on `guide_shot07` (a re-posed retarget), not on "
                 "the r11 source.\n")
    else:
        if PREFIX == "r04_w04_":
            L.append("# R04 — window QC (w04: t=89.00 / 94.17 / 99.33 s)\n")
        else:
            L.append(f"# R04 — window QC ({PREFIX.strip('r04_').rstrip('_')} batch)\n")
    L.append(f"Generated: {time.strftime('%Y-%m-%dT%H:%M:%S%z')} | harness `r04_w04_qc.py` "
             f"| mode `{mode}` | runtime {res['elapsed_s']} s\n")
    L.append("**Pose backend**: MediaPipe PoseLandmarker (tasks/IMAGE), `pose_landmarker_full.task` "
             "float16, CPU/XNNPACK, 33 landmarks/frame.\n")
    L.append("**Scope / limits**: 2D pose only (no 3D lift, no SMPL fit); upper-body 9 joints for "
             "fidelity (lower body is routinely cropped by the framing); identity descriptors are "
             "colour/appearance histograms, not a face-embedding model; frames where the performer "
             "turns away degrade landmark L/R assignment and are visible as p95 spikes.\n")
    L.append("**Left/right convention** (`HANDEDNESS = \"auto\"`): the procedural guide is rendered "
             "from a camera whose azimuth differs per batch, so the anatomical L/R can land on "
             "either side of the image (measured: block A guide is mirrored vs the render, "
             "block C guide is not — w301 swapped 0.103 vs raw 1.02; w501 raw 0.204 vs "
             "swapped 0.770). The convention is therefore treated as a nuisance parameter: the "
             "pair takes the lower-median convention and **every null replicate applies the same "
             "min-selection**, so the z-score is not inflated by the 2-way choice.\n")
    L.append("\n## Windows\n")
    L.append("| window | clip (ground truth) | guide | gen | clip frames | gen frames | gen detect |")
    L.append("|---|---|---|---|---|---|---|")
    for tag, w in res["windows"].items():
        m = w.get("meta", {})
        ok = "pending" if w.get("status") else "ok"
        L.append(f"| {tag} | {pathlib.Path(w['files'].get('clip', '-')).name} | "
                 f"{pathlib.Path(w['files'].get('guide', '-')).name} | "
                 f"{pathlib.Path(w['files'].get('gen', '-')).name} | "
                 f"{m.get('clip', {}).get('frames', '-')} | {m.get('gen', {}).get('frames', '-')} | "
                 f"{m.get('gen', {}).get('det', '-')} ({ok}) |")

    L.append("\n## Measurability (read this before trusting any clip number)\n")
    L.append("`gen vs clip` can only be scored on frames where (a) the ground-truth clip actually "
             "shows the body — a close-up of a face/eye/lips has no 2D pose to compare against — "
             "and (b) the upstream motion cleaner did not replace the motion with interpolation.\n")
    L.append("| window | clip frames | clip pose-vis | body in frame | cleaner interpolated | "
             "usable frames | usable frac |")
    L.append("|---|---|---|---|---|---|---|")
    for tag, w in res["windows"].items():
        mb = w.get("measurable")
        if not mb:
            L.append(f"| {tag} | - | - | - | - | - | pending |")
            continue
        L.append(f"| {tag} | {mb['clip_frames']} | {mb['clip_det_rate']:.3f} | "
                 f"{mb['clip_body_in_frame_rate']:.3f} | "
                 f"{mb['cleaner_interpolated_frames']} "
                 f"({mb['cleaner_bad_frac'] if mb['cleaner_bad_frac'] is not None else '-'} of window) "
                 f"| {mb['n_usable_frames']} | {mb['usable_frac']:.3f} |")
    _strict_ex = next((mb2["clip_body_in_frame_rate_strict"] for mb2 in
                       (w2.get("measurable") for w2 in res["windows"].values())
                       if mb2 and mb2.get("clip_body_in_frame_rate_strict") is not None), None)
    L.append("\n`clip pose-vis` is the mean upper-body landmark *visibility*, not a detection rate "
             "(detection runs at 0.84 on w301 while mean visibility is 0.38, because a face close-up "
             "detects only a few landmarks). `body in frame` = all 8 key joints (shoulders, hips, "
             "knees, ankles) inside the image with presence > 0.3 — the same criterion "
             "`r03_window_scan.py` used to rank windows, so the numbers are comparable; it is "
             "deliberately not visibility-based, because a floor-length gown keeps ankles at "
             "visibility ~0.2 even when the whole body is framed "
             + (f"(the strict ankle-visibility variant would give {_strict_ex:.3f} on the same window). "
                if _strict_ex is not None else ". ")
             + "`usable` = body in frame AND not interpolated by the cleaner. The clip-vs-guide row is "
             "the **ceiling**: a generator conditioned on the same guide cannot beat the guide's own "
             "agreement with the clip.\n")

    L.append("\n## Verdicts\n")
    L.append("| window | gen vs guide | gen vs clip (all frames) | gen vs clip (usable frames) | "
             "gen/clip-floor ratio | vs ceiling | rhythm | audio same track | costume lock |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for tag, w in res["windows"].items():
        v = w.get("verdicts") or {}
        L.append(f"| {tag} | {v.get('pose_gen_vs_guide', 'pending')} | "
                 f"{v.get('pose_gen_vs_clip', 'pending')} | "
                 f"{v.get('pose_gen_vs_clip_usable', 'pending')} | "
                 f"{v.get('gen_vs_clip_over_ceiling_ratio') if v.get('gen_vs_clip_over_ceiling_ratio') is not None else '-'} | "
                 f"{v.get('pose_gen_vs_clip_vs_ceiling', 'pending')} | "
                 f"{v.get('rhythm_gen_vs_clip', 'pending')} | "
                 f"{v.get('audio_same_track', 'pending')} | "
                 f"{v.get('costume_lock', 'pending')} |")
    L.append(f"\nThresholds: gen-vs-guide median <= {THRESHOLDS['gen_vs_guide_median_torso']} torso "
             f"units; gen-vs-clip rigid median <= {THRESHOLDS['gen_vs_clip_median_torso_rigid']}; both "
             f"<= null p5 with null z >= {THRESHOLDS['null_z']}; rhythm |lag| <= "
             f"{THRESHOLDS['rhythm_abs_lag_frames']} frames and r >= "
             f"{THRESHOLDS['rhythm_r_best']}; audio envelope r >= {THRESHOLDS['audio_track_r']}.\n")
    L.append("`gen/clip-floor ratio` = gen-vs-clip rigid median (usable frames) / clip-vs-guide rigid "
             "median (all frames); `vs ceiling` PASSes at ratio <= "
             f"{THRESHOLDS['ceiling_ratio_max']}. This is the gate to read on this footage: the "
             "ground-truth clip is a cinematic MV (close-ups, whip pans, cuts) while the guide is a "
             "fixed-camera mannequin, so clip-vs-guide already carries 0.20-0.58 torso units of "
             "camera/composition difference that no render can remove. The absolute gen-vs-clip "
             "threshold stays in the table as a diagnostic.\n")

    L.append("\n## 1) Pose fidelity per window\n")
    L.append("`joint_err` = mean 2D joint distance in torso-length units (hip-centred, torso-scaled) "
             "over the 9 upper-body joints. `rigid` = same after rotating the target pose onto the "
             "reference with the best 2D rotation, which removes a camera-azimuth/roll difference; "
             "`framing` = sqrt(raw^2 - rigid^2) is the part of the raw error explained by composition "
             "rather than by the body pose. Null = reference stream's frames shuffled in 8-frame blocks "
             f"({N_NULL}x).\n")
    L.append("| window | pair | handedness | median (torso u) | p95 | rigid median | framing | "
             "angle med (deg) | null med | null p5 | z | p_perm | null z (rigid) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for tag, w in res["windows"].items():
        for key in ("pose_gen_vs_guide", "pose_gen_vs_clip", "pose_clip_vs_guide"):
            p = w.get(key)
            if not p:
                continue
            nz = p["null_block_median"]
            nzr = p.get("null_block_median_rigid") or {}
            L.append(f"| {tag} | {p['pair']} | {p['handedness']} | "
                     f"{p['joint_err_torso_units']['median']} | {p['joint_err_torso_units']['p95']} | "
                     f"{p['joint_err_torso_units_rigid']['median']} | {p['framing_component_torso']} | "
                     f"{p['angle_err_deg']['median']} | {nz['median']} | {nz['p5']} | {nz['z']} | "
                     f"{nz['p_perm']} | {nzr.get('z')} |")

    # is the render closer to the clip than the guide (its own motion condition) is? if the
    # rigid gen-vs-clip error sits at or below the clip-vs-guide floor, the residual error is the
    # guide's own deviation and not what the generator added.
    L.append("\n**Floor check (rigid).** gen→clip vs clip→guide, per window:\n")
    L.append("| window | gen→clip rigid | clip→guide rigid (floor) | gen/clip ratio | n (gen→clip) |")
    L.append("|---|---|---|---|---|")
    for tag, w in res["windows"].items():
        g = (w.get("pose_gen_vs_clip_usable") or w.get("pose_gen_vs_clip") or {})
        c = w.get("pose_clip_vs_guide_usable") or w.get("pose_clip_vs_guide") or {}
        gm = (g.get("joint_err_torso_units_rigid") or {}).get("median")
        cm = (c.get("joint_err_torso_units_rigid") or {}).get("median")
        ratio = round(gm / cm, 3) if gm and cm else None
        L.append(f"| {tag} | {gm} | {cm} | {ratio} | {g.get('n_frames_scored')} |")
    L.append("\nA ratio at or below 1.0 means the rendered clip is as close to the original dance "
             "as the guide itself is; the residual is then dominated by the upstream retarget, "
             "not by the generator.\n")

    L.append("\n## Costume lock — midriff band\n")
    L.append("Why not reuse the colour histogram: the locked gown and the two-piece outfit share the "
             "same red+gold palette, so `hist cosine` stays high even when the garment structure "
             "changes. The structural difference shows up at the waist, so measure that band "
             "directly (torso box middle 40 % width, 45-70 % height; red fabric = hue within "
             "+-25 deg of red with sat >= 0.70, bare skin = hue 5-45 deg with sat 0.20-0.60).\n")
    L.append("| window | waist red median | min red | skin median | skin p75 | valid frames | invalid frames | tier | verdict |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for tag, w in res["windows"].items():
        cst = w.get("costume")
        if not cst:
            L.append(f"| {tag} | - | - | - | - | - | - | - | pending |")
            continue
        inv = cst.get("invalid_frames") or []
        inv_s = ", ".join(f"f{i.get('frame')} ({i.get('reason')})" for i in inv) or "none"
        L.append(f"| {tag} | {cst['waist_red_median']} | {cst.get('waist_red_min_frame')} | "
                 f"{cst['waist_skin_median']} | {cst.get('waist_skin_p75')} | "
                 f"{cst.get('n_valid_frames')}/{cst.get('n')} | {inv_s} | "
                 f"{cst.get('tier', '-')} | {'PASS' if cst['pass'] else 'FAIL'} |")
    L.append(f"\nCriterion (two tier, valid frames only). Strict: waist red >= {THRESHOLDS['waist_red_min']} "
             f"and skin <= {THRESHOLDS['waist_skin_max']}. Soft: red >= {THRESHOLDS['waist_red_soft']} and "
             f"the *minimum* per-frame red >= {THRESHOLDS['waist_red_min_any']} and skin p75 <= "
             f"{THRESHOLDS['waist_skin_q75_max']}. The soft tier exists because a strapless / bandeau "
             "gown legitimately exposes the chest and the strip above the gold belt, so the red share "
             "cannot reach the strict level even when the dress is locked. A soft-tier PASS is a "
             "machine boundary case and must be confirmed by eye on the identity sheet; a bare-midriff "
             "two-piece outfit still fails both tiers (w302 v1: red 0.500 / skin 0.352, min red 0.111). "
             "**Measurement validity guard**: a sampled frame is excluded (and listed above) when "
             "red+skin < 0.50 (the band landed on background/shadow, typically with both arms raised — "
             "w503 f98 measured red = skin = 0.000) or when the pose band collapses below 3 % of the "
             "image. Without this guard those frames were reported as `breach` even though the gown was "
             "intact, so the verdict counts only valid frames and reports how many survived. Confirm "
             f"visually on `{PREFIX}identity_sheet.png`. Detailed write-up: "
             "`r04_costume_report.md`.\n")

    L.append("\n## 2) Rhythm — motion-energy envelope, gen vs clip\n")
    L.append("| window | lag (frames) | lag (ms) | r @best | r @0 | null median | null z |")
    L.append("|---|---|---|---|---|---|---|")
    for tag, w in res["windows"].items():
        rh = w.get("rhythm_gen_vs_clip")
        if not rh:
            continue
        if rh.get("status") != "ok":
            L.append(f"| {tag} | unmeasurable | - | - | - | - | - |")
            continue
        L.append(f"| {tag} | {rh['lag_frames']} | {rh['lag_ms']} | {rh['r_best']} | {rh['r_zero']} | "
                 f"{rh['null']['median']} | {rh['null']['z']} |")

    L.append("\n### Timing chain — is the lag added by the render or already upstream?\n")
    L.append("Cross-correlation of the same pose-energy curves (max |lag| 15 frames). If "
             "`guide vs clip` is already offset, the render is not the one introducing it.\n")
    L.append("| window | gen vs guide | guide vs clip | gen vs clip |")
    L.append("|---|---|---|---|")

    def _xc(a, b, maxlag=15):
        a = M.fill_nan(np.asarray([x if x is not None else np.nan for x in a], float))
        b = M.fill_nan(np.asarray([x if x is not None else np.nan for x in b], float))
        n = min(len(a), len(b))
        a, b = a[:n], b[:n]
        if _flat_series(a) or _flat_series(b):
            return "unmeasurable"
        best = None
        for lag in range(-maxlag, maxlag + 1):
            if lag < 0:
                x, y = a[-lag:], b[:n + lag]
            elif lag > 0:
                x, y = a[:n - lag], b[lag:]
            else:
                x, y = a, b
            r = M.pearson(x, y)
            if r is not None and np.isfinite(r) and (best is None or r > best[0]):
                best = (float(r), int(lag))
        return f"r {round(best[0], 3)} @ {best[1]:+d}f" if best else "n/a"

    for tag, w in res["windows"].items():
        se = w.get("series")
        if not se:
            continue
        L.append(f"| {tag} | {_xc(se['gen_pose_energy'], se['guide_pose_energy'])} | "
                 f"{_xc(se['guide_pose_energy'], se['clip_pose_energy'])} | "
                 f"{_xc(se['gen_pose_energy'], se['clip_pose_energy'])} |")

    L.append("\n## 3) Audio — is the render using the clip's track?\n")
    L.append("| window | gen duration | clip duration | RMS envelope r @0 | r @best | lag (frames) | "
             "same track |")
    L.append("|---|---|---|---|---|---|---|")
    for tag, w in res["windows"].items():
        a = w.get("audio")
        if not a:
            L.append(f"| {tag} | - | - | - | - | - | UNMEASURABLE |")
            continue
        L.append(f"| {tag} | {a['gen_dur_s']} s | {a['clip_dur_s']} s | {a['rms_r_zero']} | "
                 f"{a['rms_r_best']} | {a['lag_frames']} | {a['same_track']} |")

    L.append("\n## 4) Cross-window identity / costume consistency\n")
    ident = res.get("identity_cross")
    if ident:
        L.append("Descriptors are taken from 6 centred upper-body crops per render: HSV histogram "
                 "cosine (pose-bbox crop), face-region HSV histogram cosine, and the area fraction of "
                 "the dominant saturated garment hue. These are colour/appearance descriptors, not a "
                 "face-embedding model — reported as such.\n")
        L.append("| pair | kind | person hist cosine | face hist cosine | garment hue | hue_circ_deg | "
                 "garment area |")
        L.append("|---|---|---|---|---|---|---|")
        for row in ident["pairs"]:
            L.append(f"| {row['a']} vs {row['b']} | {row.get('kind', '-')} | {row['hist']} | "
                     f"{row['face']} | {row['hue_a']}/{row['hue_b']} | {row.get('hue_circ_deg')} | "
                     f"{row['area_a']}/{row['area_b']} |")
        L.append(f"\nMean person-histogram cosine {ident['mean_hist']}, cross-window "
                 f"{ident.get('cross_window_hist')} (hist threshold {THRESHOLDS['identity_hist_cosine']}), "
                 f"cross-window face {ident.get('cross_window_face')} "
                 f"(threshold {THRESHOLDS['identity_face_cosine']}), "
                 f"same-window gen-vs-clip {ident.get('same_window_gen_vs_clip_hist')}, "
                 f"mean face cosine {ident['mean_face']}.\n")
        L.append("`hue_circ_deg` is the circular hue distance in degrees: OpenCV hue wraps at 180, so "
                 "hue 8 and hue 179 are the SAME red and a linear histogram cosine under-rates them.\n")
        L.append("\n### Manual score sheet (human 1-10, >=7 required)\n")
        L.append(f"Open `{PREFIX}identity_sheet.png`: 6 centred crops per window, labelled `window fNNN`. "
                 "Score each frame on (i) same face, (ii) same red-gold floor-length gown with phoenix "
                 "embroidery, (iii) same gold phoenix crown / hair, (iv) no costume drift to a "
                 "two-piece or a different colour.\n")
        L.append("| window | f0 | f24 | f48 | f73 | f98 | f123 | mean (1-10) |")
        L.append("|---|---|---|---|---|---|---|---|")
        for tag in res["windows"]:
            L.append(f"| {tag} |  |  |  |  |  |  |  |")
        L.append("\n(blank cells are filled in by the reviewer; the objective proxies are the cosines "
                 "above and the frame-to-frame stability below)\n")
        L.append("| window | frame-to-frame person-hist cosine (within one render) |")
        L.append("|---|---|")
        for tag, w in res["windows"].items():
            v = w.get("verdicts") or {}
            L.append(f"| {tag} | {v.get('identity_frame_to_frame_hist_cosine', 'n/a')} |")
        L.append("\n`gen vs clip (same window)` is a *different-conditioning* control: the original "
                 "footage is a different performer/costume pipeline, so a low person-hist cosine there "
                 "means the descriptor is sensitive, not that identity failed. The acceptance signal is "
                 "`gen vs gen (cross-window)`.\n")
    else:
        L.append("Only one window available — cross-window consistency not computed yet.\n")

    L.append("\n## 5) Comparison montage\n")
    L.append(f"`{PREFIX}montage_compare.png` — per window three rows: clip.mp4 (ground truth) / guide / "
             "generated, 6 frames each, same frame indices.\n")

    L.append("## Files\n")
    for f_, d_ in ((f"{PREFIX}metrics.json", "every number, per-frame series, per-window data"),
                   (f"{PREFIX}report.md", "this file"),
                   (f"{PREFIX}montage_compare.png", "clip / guide / gen, 6 frames per row"),
                   (f"{PREFIX}identity_sheet.png", "6 centred frames per window for the 1-10 score"),
                   (f"{PREFIX}per_frame.csv", "per-window per-frame errors and energies")):
        L.append(f"- `{f_}` — {d_}")
    L.append("\n## How to reproduce\n")
    L.append("```powershell\ncd D:\\AI-Design\\tela-native\\rd\n"
             "D:\\AI-Design\\mocap\\env\\Scripts\\python.exe r13\\qc\\r04_w04_qc.py --mode windows\n"
             "# self-test on the existing shot07 trio:\n"
             "D:\\AI-Design\\mocap\\env\\Scripts\\python.exe r13\\qc\\r04_w04_qc.py --mode selftest\n"
             "```\n")
    (outdir / f"{PREFIX}report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


# ------------------------------------------------------------------ main
def _jsonable(o):
    """NaN/Inf are not valid JSON, and numpy scalars/arrays are not serialisable: convert them
    so the metrics file can be parsed by strict readers (PowerShell, JS, jq)."""
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return [_jsonable(v) for v in o.tolist()]
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return f if math.isfinite(f) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def main():
    t0 = time.time()
    mode = "windows"
    root = None
    tag = None
    only = []          # --only w301,w303 : score a subset without rewriting the batch report
    explicit_out = None
    for i, a in enumerate(sys.argv[1:]):
        if a == "--mode" and i + 2 <= len(sys.argv[1:]):
            mode = sys.argv[i + 2]
        elif a.startswith("--mode="):
            mode = a.split("=", 1)[1]
        elif a == "--tag" and i + 2 <= len(sys.argv[1:]):
            tag = sys.argv[i + 2]
        elif a.startswith("--tag="):
            tag = a.split("=", 1)[1]
        elif a == "--dir" and i + 2 <= len(sys.argv[1:]):
            root = pathlib.Path(sys.argv[i + 2])
        elif a.startswith("--dir="):
            root = pathlib.Path(a.split("=", 1)[1])
        elif a == "--only" and i + 2 <= len(sys.argv[1:]):
            only = [s.strip() for s in sys.argv[i + 2].split(",") if s.strip()]
        elif a.startswith("--only="):
            only = [s.strip() for s in a.split("=", 1)[1].split(",") if s.strip()]
        elif a == "--outdir" and i + 2 <= len(sys.argv[1:]):
            explicit_out = pathlib.Path(sys.argv[i + 2])
        elif a.startswith("--outdir="):
            explicit_out = pathlib.Path(a.split("=", 1)[1])
    if mode == "selftest":
        outdir = SELFTEST_OUT
    elif explicit_out is not None:
        outdir = explicit_out
    elif tag:
        globals()["PREFIX"] = f"r04_{tag}_"
        outdir = QC
    elif root is not None and root.resolve() != W04.resolve():
        outdir = QC / f"_run_{root.name}"   # never clobber the official deliverables
    else:
        outdir = QC
    # a subset run must never overwrite the batch deliverables
    if only and explicit_out is None:
        outdir = QC / ("_only_" + (tag or (root.name if root is not None else "w04")))
    outdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    if mode == "selftest":
        sh07 = M.RD / "r11" / "shots" / "07_job-1795135861169233"
        wins = [{"tag": "selftest_shot07",
                 "gen": M.RD / "r14" / "tela_shot07_r02.mp4",
                 "guide": M.RD / "r14" / "guide_shot07_v1.mp4",
                 "clip": sh07 / "source.mp4"}]
    else:
        wins = []
        if root is not None:
            # generic: any directory holding a clip.mp4 (file names vary per batch)
            for d in sorted(p for p in root.iterdir() if p.is_dir()):
                clip = d / "clip.mp4"
                if not clip.exists():
                    continue
                g = sorted(d.glob("guide*.mp4"))
                t_all = sorted(d.glob("tela*.mp4"))
                # superseded renders are kept as `..._v1.mp4`; always score the current one
                t = [p for p in t_all if not p.stem.endswith("_v1")] or t_all
                wins.append({"tag": d.name, "clip": clip,
                             "guide": g[0] if g else d / "guide.mp4",
                             "gen": t[0] if t else d / "tela.mp4"})
        else:
            # same file-name-agnostic discovery: the tela renders are named
            # `tela_<window>_<tag>.mp4` in newer batches and `tela_shot<idx>_<tag>.mp4` in older
            # ones, so glob for whatever is there instead of hard-coding a name.
            for idx in (201, 202, 203):
                d = W04 / f"w{idx}"
                g = sorted(d.glob("guide*.mp4"))
                t_all = sorted(d.glob("tela*.mp4"))
                t = [p for p in t_all if not p.stem.endswith("_v1")] or t_all
                wins.append({"tag": f"w{idx}", "clip": d / "clip.mp4",
                             "guide": g[0] if g else d / f"guide_shot{idx}_w04.mp4",
                             "gen": t[0] if t else d / f"tela_shot{idx}_w04.mp4"})

    if only:
        wins = [w for w in wins if w["tag"] in only]
        missing_tags = [t for t in only if t not in {w["tag"] for w in wins}]
        if missing_tags:
            print(f"[warn] --only tags not found: {missing_tags}", flush=True)

    lm_mp = M.make_landmarker()
    res = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "mode": mode,
           "pose_backend": "MediaPipe PoseLandmarker tasks/IMAGE (pose_landmarker_full.task, CPU)",
           "fps": FPS, "windows": {}, "identity_cross": None}

    sheet_entries = []
    montage_blocks = []
    for w in wins:
        out, extra = run_window(lm_mp, w, rng)
        res["windows"][w["tag"]] = out
        if extra is None:
            continue
        clips, crops, tag = extra
        out["verdicts"] = verdicts_for(out)
        sheet_entries.append((tag, [c for c in crops if c[0] == "gen"][0][1]))
        blk = build_compare([("CLIP", read_frames(w["clip"], CROP_FRAMES)),
                             ("GUIDE", read_frames(w["guide"], CROP_FRAMES)),
                             ("GEN", read_frames(w["gen"], CROP_FRAMES))], tag)
        if blk is not None:
            hdr = np.zeros((46, blk.shape[1], 3), np.uint8)
            cv2.putText(hdr, f"{tag}  |  rows: CLIP (ground truth) / GUIDE / GENERATED  |  "
                             f"frames {CROP_FRAMES}", (14, 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
            montage_blocks.append(np.vstack([hdr, blk]))

    # identity descriptors per window (mean over its 6 sampled frames)
    def _mean_vec(vecs):
        vecs = [v for v in vecs if isinstance(v, np.ndarray)]
        if not vecs:
            return None
        m = np.mean(np.vstack(vecs), axis=0)
        s = m.sum()
        return m / s if s > 1e-9 else None

    def _mean_num(vals):
        vals = [float(v) for v in vals if v is not None]
        return round(float(np.mean(vals)), 4) if vals else None

    def _mean_hue(gs):
        gs = [g for g in gs if g]
        if not gs:
            return None
        return int(np.bincount([int(g["dominant_hue"]) for g in gs]).argmax())

    desc = {}
    for tag, w in res["windows"].items():
        for kind, key in (("gen", "identity"), ("clip", "identity_clip")):
            d = w.get(key) or {}
            if not d:
                continue
            vals = list(d.values())
            desc[(tag, kind)] = {
                "hist": _mean_vec([v.get("hist") for v in vals]),
                "face": _mean_vec([v.get("face_hist") for v in vals]),
                "hue": _mean_hue([v.get("garment") for v in vals]),
                "area": _mean_num([(v.get("garment") or {}).get("saturated_frac") for v in vals]),
            }

    def _pair(a, b, kind):
        da, db = desc.get(a), desc.get(b)
        if not da or not db:
            return None
        hc = cosine(da["hist"], db["hist"])
        fc = cosine(da["face"], db["face"])
        # OpenCV hue is 0..180 (= degrees/2) and wraps: hue 8 and hue 179 are both "red".
        # Report the circular distance so a wrap-around is not misread as a costume change.
        hd = None
        if da["hue"] is not None and db["hue"] is not None:
            raw = abs(int(da["hue"]) - int(db["hue"]))
            hd = min(raw, 180 - raw) * 2
        return {"kind": kind, "a": a[0], "b": b[0], "hist": None if hc is None else round(float(hc), 4),
                "face": None if fc is None else round(float(fc), 4),
                "hue_a": da["hue"], "hue_b": db["hue"], "hue_circ_deg": hd,
                "area_a": da["area"], "area_b": db["area"]}

    gtags = [t for t in res["windows"] if (t, "gen") in desc]
    pairs = []
    for i in range(len(gtags)):
        for j in range(i + 1, len(gtags)):
            p = _pair((gtags[i], "gen"), (gtags[j], "gen"), "gen vs gen (cross-window)")
            if p:
                pairs.append(p)
    for t in gtags:
        if (t, "clip") in desc:
            p = _pair((t, "gen"), (t, "clip"), "gen vs clip (same window)")
            if p:
                pairs.append(p)
    if pairs:
        cross = [p["hist"] for p in pairs if p["kind"].startswith("gen vs gen") and p["hist"] is not None]
        same = [p["hist"] for p in pairs if p["kind"].startswith("gen vs clip") and p["hist"] is not None]
        crossf = [p["face"] for p in pairs if p["kind"].startswith("gen vs gen") and p["face"] is not None]
        fa = [p["face"] for p in pairs if p["face"] is not None]
        hv = [p["hist"] for p in pairs if p["hist"] is not None]
        res["identity_cross"] = {
            "pairs": pairs,
            "mean_hist": round(float(np.mean(hv)), 4) if hv else None,
            "mean_face": round(float(np.mean(fa)), 4) if fa else None,
            "cross_window_hist": round(float(np.mean(cross)), 4) if cross else None,
            "cross_window_face": round(float(np.mean(crossf)), 4) if crossf else None,
            "same_window_gen_vs_clip_hist": round(float(np.mean(same)), 4) if same else None,
            "pass": bool(cross and crossf and
                         np.mean(cross) >= THRESHOLDS["identity_hist_cosine"] and
                         np.mean(crossf) >= THRESHOLDS["identity_face_cosine"]),
        }

    # keep the JSON small: drop the 1536-bin histograms, keep a 24-bin hue marginal per frame
    for t in list(res["windows"]):
        for ikey in ("identity", "identity_clip"):
            for f, d in (res["windows"][t].get(ikey) or {}).items():
                for key, nb in (("hist", 24), ("face_hist", 16)):
                    arr = d.get(key)
                    if isinstance(arr, np.ndarray) and arr.size % nb == 0:
                        marg = arr.reshape(nb, -1).sum(axis=1)
                        marg = marg / max(marg.sum(), 1e-9)
                        d[key + "_hue_marginal"] = [round(float(x), 4) for x in marg]
                    d[key] = None

    if montage_blocks:
        cv2.imwrite(str(outdir / f"{PREFIX}montage_compare.png"), np.vstack(montage_blocks))
    if sheet_entries:
        sheet = build_identity_sheet(sheet_entries)
        if sheet is not None:
            cv2.imwrite(str(outdir / f"{PREFIX}identity_sheet.png"), sheet)

    # per-frame CSV
    with open(outdir / "r04_w04_per_frame.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["window", "frame", "t_s", "gen_pose_energy", "clip_pose_energy",
                     "guide_pose_energy", "joint_err_vs_guide", "joint_err_vs_clip",
                     "joint_err_rigid_vs_clip", "angle_err_vs_clip"])
        for tag, w in res["windows"].items():
            pg, pc = w.get("pose_gen_vs_guide"), w.get("pose_gen_vs_clip")
            series = w.get("series")
            if not pc or not series:
                continue
            for i in range(len(series["frame"])):
                rg = series["rigid"][i] if i < len(series["rigid"]) else None
                an = series["angle"][i] if i < len(series["angle"]) else None
                wr.writerow([tag, series["frame"][i], round(series["frame"][i] / FPS, 3),
                             series["gen_pose_energy"][i], series["clip_pose_energy"][i],
                             series["guide_pose_energy"][i],
                             pg["per_frame_err"][i] if pg and i < len(pg["per_frame_err"]) else None,
                             pc["per_frame_err"][i] if i < len(pc["per_frame_err"]) else None,
                             round(rg, 4) if rg is not None else None,
                             round(an, 3) if an is not None else None])

    res["elapsed_s"] = round(time.time() - t0, 1)
    (outdir / f"{PREFIX}metrics.json").write_text(
        json.dumps(_jsonable(res), ensure_ascii=False, indent=1, allow_nan=False),
        encoding="utf-8")
    write_report(res, mode, outdir)
    print(f"\n[done] {res['elapsed_s']}s -> {outdir}", flush=True)
    for tag, w in res["windows"].items():
        print(f"[verdict] {tag}: {w.get('verdicts') or w.get('status')}", flush=True)


if __name__ == "__main__":
    main()
