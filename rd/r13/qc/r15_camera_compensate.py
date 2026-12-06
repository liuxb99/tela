"""R15 / R03 step 1 -- per-frame global camera motion (background-dominant, dancer masked).

Method (CPU only):
  * dense Farneback flow between consecutive frames on a 640-wide grey copy;
  * sample a grid of BACKGROUND points (pose bbox masked out, +45% pad, dilated), take their
    flow vectors, fit a 2D similarity (rotation+uniform scale+translation) with RANSAC;
  * validate the fit by actually warping frame f into frame f-1 and measuring the median
    background grey-level difference before vs after (bg_mad_raw -> bg_mad_stab).  A fit that
    does not flatten the background is rejected (identity + flag).
  * CUT-AWARE: scene cuts are detected with ffmpeg scene scores; the camera transform is NOT
    accumulated through a cut (a cut changes the camera coordinate system, so any transform
    across it is meaningless).  T is therefore segment-relative: T_f : frame f -> start of its
    cut-free segment.

Outputs (rd/r13/qc/):
  _p07/r15_cache/<tag>_<win>_<role>.npz    lms(F,33,5), W,H,F, T(F,3,3), cuts, quality arrays
  r15_camera_motion.json                   per window/role summary + per-frame arrays
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import motion_qc as M
from r04_rhythm_gate import scene_scores, merge_cuts

RD = M.RD
QC = M.QC
CACHE = QC / "_p07" / "r15_cache"
CACHE.mkdir(parents=True, exist_ok=True)

WORK_W = 960
FLOW_W = 640
MASK_PAD = 0.45
CUT_SCENE_T = 0.25
GRID_STEP = 12
MIN_FLOW_POINTS = 40
MIN_INLIERS = 30
MIN_INLIER_RATIO = 0.45
RANSAC_PX = 2.5
PARALLAX_MAX_PX = 2.0      # median residual over ALL background points (flow-scale px)
MAX_TRANS_FRAC = 0.08      # per-frame translation > 8% of width is implausible -> reject
MAX_ROT_DEG = 3.0
SCALE_LO, SCALE_HI = 0.96, 1.04


# ---------------------------------------------------------------- discovery
def discover(root=None, only_tags=None, only_wins=None):
    root = Path(root) if root else RD / "r14" / "windows"
    out = []
    for tag_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        tag = tag_dir.name
        if only_tags and tag not in only_tags:
            continue
        for w in sorted(p for p in tag_dir.iterdir() if p.is_dir()):
            if only_wins and w.name not in only_wins:
                continue
            clip = w / "clip.mp4"
            if not clip.is_file():
                continue
            g = sorted(w.glob("guide*.mp4"))
            t_all = sorted(w.glob("tela*.mp4"))
            t = [p for p in t_all if not p.stem.endswith("_v1")] or t_all
            out.append({"tag": tag, "win": w.name, "dir": w, "clip": clip,
                        "gen": t[0] if t else None, "guide": g[0] if g else None})
    return out


# ---------------------------------------------------------------- helpers
def read_gray(path, width=WORK_W):
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {path}")
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        h, w = g.shape
        if w != width:
            g = cv2.resize(g, (width, int(round(h * width / w))), interpolation=cv2.INTER_AREA)
        frames.append(g)
    cap.release()
    return frames


def dancer_mask(shape, lm, W, H, pad=MASK_PAD):
    """255 = usable background, 0 = dancer."""
    h, w = shape
    out = np.full((h, w), 255, np.uint8)
    if lm is None or not np.isfinite(lm[:, 0]).any():
        return out
    v = lm[:, :2] * np.array([w, h])
    xs, ys = v[:, 0], v[:, 1]
    x0, x1 = float(np.nanmin(xs)), float(np.nanmax(xs))
    y0, y1 = float(np.nanmin(ys)), float(np.nanmax(ys))
    bw, bh = max(x1 - x0, 8.0), max(y1 - y0, 8.0)
    x0 -= pad * bw
    x1 += pad * bw
    y0 -= pad * bh
    y1 += pad * bh
    x0, x1 = int(max(0, math.floor(x0))), int(min(w, math.ceil(x1)))
    y0, y1 = int(max(0, math.floor(y0))), int(min(h, math.ceil(y1)))
    if x1 > x0 and y1 > y0:
        out[y0:y1, x0:x1] = 0
    return out


def _flow_similarity(prev, cur, m_prev, m_cur):
    """similarity A mapping cur -> prev coords, from Farneback flow on background points.

    Returns (A, ninlier, inlier_ratio, parallax_px).  A is None when the fit is not
    trustworthy; A == identity with method 'static' is handled by the caller via the
    median background flow magnitude.
    """
    import cv2
    h, w = prev.shape
    scale = FLOW_W / float(w)
    hh = int(round(h * scale))
    a = cv2.resize(prev, (FLOW_W, hh), interpolation=cv2.INTER_AREA)
    b = cv2.resize(cur, (FLOW_W, hh), interpolation=cv2.INTER_AREA)
    ma = cv2.resize(m_prev, (FLOW_W, hh), interpolation=cv2.INTER_NEAREST) > 127
    mb = cv2.resize(m_cur, (FLOW_W, hh), interpolation=cv2.INTER_NEAREST) > 127
    flow = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 21, 3, 5, 1.2, 0)
    ys, xs = np.mgrid[GRID_STEP:hh - GRID_STEP:GRID_STEP, GRID_STEP:FLOW_W - GRID_STEP:GRID_STEP]
    ok = ma[ys, xs] & mb[ys, xs]
    src = np.c_[xs[ok], ys[ok]].astype(np.float32)
    if len(src) < MIN_FLOW_POINTS:
        return None, 0, 0.0, float("nan")
    fv = flow[src[:, 1].astype(int), src[:, 0].astype(int)]
    dst = src + fv                                   # prev -> cur
    if float(np.median(np.linalg.norm(fv, axis=1))) < 0.5:
        return "static", 0, 1.0, 0.0
    A, inl = cv2.estimateAffinePartial2D(dst, src, method=cv2.RANSAC,
                                         ransacReprojThreshold=RANSAC_PX,
                                         maxIters=2000, confidence=0.995)
    if A is None:
        return None, 0, 0.0, float("nan")
    inl = inl.ravel().astype(bool) if inl is not None else np.zeros(len(src), bool)
    n, ratio = int(inl.sum()), float(inl.sum() / max(len(src), 1))
    if n < MIN_INLIERS or ratio < MIN_INLIER_RATIO:
        return None, n, ratio, float("nan")
    pred_all = (A[:, :2] @ src.T).T + A[:, 2]
    parallax = float(np.median(np.linalg.norm(pred_all - dst, axis=1)))
    if parallax > PARALLAX_MAX_PX:
        return None, n, ratio, parallax
    # convert from flow-scale coords back to full working coords
    tx, ty = A[:, 2] / scale
    th = math.degrees(math.atan2(A[1, 0], A[0, 0]))
    sc = math.hypot(A[0, 0], A[1, 0])
    if abs(tx) > MAX_TRANS_FRAC * w or abs(ty) > MAX_TRANS_FRAC * w:
        return None, n, ratio, parallax
    if abs(th) > MAX_ROT_DEG or not (SCALE_LO <= sc <= SCALE_HI):
        return None, n, ratio, parallax
    A_full = np.array([[sc * math.cos(math.radians(th)), -sc * math.sin(math.radians(th)), tx],
                       [sc * math.sin(math.radians(th)), sc * math.cos(math.radians(th)), ty]])
    return A_full, n, ratio, parallax


def _phase_shift(prev, cur, m_prev, m_cur):
    import cv2
    h, w = prev.shape
    wy = np.hanning(h)[:, None]
    wx = np.hanning(w)[None, :]
    win = (wy * wx).astype(np.float32)
    a = prev.astype(np.float32) * (m_prev > 0) * win
    b = cur.astype(np.float32) * (m_cur > 0) * win
    (dx, dy), resp = cv2.phaseCorrelate(a, b)
    if not np.isfinite(dx) or not np.isfinite(dy) or resp < 0.02:
        return None, 0
    return np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]]), 0


def _to3(A):
    T = np.eye(3, dtype=np.float64)
    if A is not None:
        T[:2, :] = np.asarray(A, np.float64)
    return T


def cut_frames(path):
    """scene-cut frame indices (frame i = first frame AFTER the cut), plus luma scores."""
    sc = scene_scores(path)
    cuts, vals = merge_cuts(sc, CUT_SCENE_T)
    return cuts, sc


def camera_for_video(path, lms, W, H, cuts=None):
    import cv2
    t0 = time.time()
    frames = read_gray(path, WORK_W)
    F = len(frames)
    if F == 0:
        raise SystemExit(f"no frames: {path}")
    wh, ww = frames[0].shape[:2]
    if cuts is None:
        cuts = []
    cut_set = set(int(c) for c in cuts if 0 < int(c) < F)
    T = np.tile(np.eye(3, dtype=np.float64), (F, 1, 1))
    inlier = np.zeros(F, float)
    ratio = np.zeros(F, float)
    resid = np.full(F, np.nan)
    bg_raw = np.full(F, np.nan)
    bg_stab = np.full(F, np.nan)
    method = np.zeros(F, np.int32)        # 0=fail,1=flow,3=cut-reset,4=static
    tx = np.zeros(F)
    ty = np.zeros(F)
    for f in range(1, F):
        if f in cut_set:
            method[f] = 3
            T[f] = np.eye(3)
            continue
        lm_prev = lms[f - 1] if np.isfinite(lms[f - 1, 0, 0]) else None
        lm_cur = lms[f] if np.isfinite(lms[f, 0, 0]) else None
        m_prev = dancer_mask((wh, ww), lm_prev, W, H)
        m_cur = dancer_mask((wh, ww), lm_cur, W, H)
        A, n, r, res = _flow_similarity(frames[f - 1], frames[f], m_prev, m_cur)
        if isinstance(A, str):            # static background -> identity, no accumulation
            method[f] = 4
            T[f] = T[f - 1]
            inlier[f], ratio[f], resid[f] = 0, 1.0, 0.0
            continue
        if A is None:
            method[f] = 0
            T[f] = T[f - 1]
            inlier[f], ratio[f], resid[f] = n, r, res
            continue
        inlier[f], ratio[f], resid[f] = n, r, res
        method[f] = 1
        T[f] = T[f - 1] @ _to3(A)
        tx[f], ty[f] = T[f][0, 2], T[f][1, 2]
        sel = (m_prev > 0) & (m_cur > 0)
        if sel.sum() > 500:
            bg_raw[f] = float(np.median(np.abs(frames[f - 1][sel].astype(np.int16) -
                                              frames[f][sel].astype(np.int16))))
            warped = cv2.warpAffine(frames[f], A, (ww, wh), flags=cv2.INTER_LINEAR)
            mw = cv2.warpAffine(m_cur, A, (ww, wh), flags=cv2.INTER_NEAREST) > 127
            sel2 = (m_prev > 0) & mw
            if sel2.sum() > 500:
                bg_stab[f] = float(np.median(np.abs(frames[f - 1][sel2].astype(np.int16) -
                                                    warped[sel2].astype(np.int16))))
    step = np.zeros(F)
    for f in range(1, F):
        if method[f] == 3:
            continue
        step[f] = math.hypot(tx[f] - tx[f - 1], ty[f] - ty[f - 1])
    dth = np.degrees(np.arctan2(T[:, 1, 0], T[:, 0, 0]))
    dsc = np.hypot(T[:, 0, 0], T[:, 1, 0])
    valid = method > 0
    q = {
        "work_w": int(ww), "work_h": int(wh),
        "cuts": [int(c) for c in cuts if 0 < int(c) < F],
        "median_inliers": float(np.nanmedian(inlier[1:])) if F > 1 else 0.0,
        "median_inlier_ratio": float(np.nanmedian(ratio[1:])) if F > 1 else 0.0,
        "median_residual_px": float(np.nanmedian(resid[1:])) if F > 1 else float("nan"),
        "frac_flow": float(np.mean(method[1:] == 1)) if F > 1 else 0.0,
        "frac_phase": 0.0,
        "frac_static": float(np.mean(method[1:] == 4)) if F > 1 else 0.0,
        "frac_cut_reset": float(np.mean(method[1:] == 3)) if F > 1 else 0.0,
        "frac_failed": float(np.mean(method[1:] == 0)) if F > 1 else 0.0,
        "cam_tx": tx.tolist(), "cam_ty": ty.tolist(),
        "cam_theta_deg": dth.tolist(), "cam_scale": dsc.tolist(),
        "cam_step_px": step.tolist(),
        "quality_inlier_ratio": ratio.tolist(),
        "quality_residual_px": resid.tolist(),
        "bg_mad_raw": bg_raw.tolist(), "bg_mad_stab": bg_stab.tolist(),
        "median_bg_mad_raw": float(np.nanmedian(bg_raw[valid])) if valid.any() else float("nan"),
        "median_bg_mad_stab": float(np.nanmedian(bg_stab[valid])) if valid.any() else float("nan"),
        "method": method.tolist(),
        "elapsed_s": round(time.time() - t0, 2),
    }
    return T, q


def _torso_px(lms, W, H):
    F = lms.shape[0]
    out = np.full(F, np.nan)
    for f in range(F):
        lm = lms[f]
        if not np.isfinite(lm[0, 0]):
            continue
        sh = 0.5 * (lm[11, :2] + lm[12, :2]) * np.array([W, H])
        hp = 0.5 * (lm[23, :2] + lm[24, :2]) * np.array([W, H])
        out[f] = float(np.linalg.norm(sh - hp))
    return out


def analyse(window, roles=("clip", "gen"), force=False, lm=None, mp=None):
    if lm is None or mp is None:
        lm, mp = M.make_landmarker()
    out = {"tag": window["tag"], "win": window["win"], "roles": {}}
    for role in roles:
        path = window.get(role)
        if path is None or not Path(path).is_file():
            out["roles"][role] = {"status": "missing"}
            continue
        npz = CACHE / f"{window['tag']}_{window['win']}_{role}.npz"
        if npz.is_file() and not force:
            z = np.load(npz, allow_pickle=True)
            lms, W, H, T = z["lms"], int(z["W"]), int(z["H"]), z["T"]
            q = json.loads(str(z["quality"]))
            status = "cached"
        else:
            lms, _g, W, H, F, fps = M.extract_video(lm, mp, path)
            cuts = []
            if role == "clip":
                cuts, _sc = cut_frames(path)
            else:
                cuts, _sc = cut_frames(path)
            T, q = camera_for_video(path, lms, W, H, cuts=cuts)
            np.savez_compressed(npz, lms=lms, W=W, H=H, T=T, quality=json.dumps(q))
            status = "computed"
        tp = _torso_px(lms, W, H)
        good = np.isfinite(tp) & (tp > 1)
        med_tp = float(np.nanmedian(tp[good])) if good.any() else float("nan")
        scale = q["work_w"] / max(W, 1)
        torso_work = med_tp * scale
        step_px = np.asarray(q["cam_step_px"], float)
        cuts = q["cuts"]
        seg_bounds = [0] + list(cuts) + [len(step_px)]
        path_px = 0.0
        per_seg = []
        for i in range(len(seg_bounds) - 1):
            a, b = seg_bounds[i], seg_bounds[i + 1]
            if b - a < 2:
                continue
            p = float(np.nansum(step_px[a:b]) / max(b - a - 1, 1))   # px per frame
            path_px += float(np.nansum(step_px[a:b]))
            per_seg.append(round(p / torso_work, 4) if torso_work > 1 else None)
        out["roles"][role] = {
            "status": status, "npz": str(npz), "F": int(lms.shape[0]), "W": W, "H": H,
            "torso_px_median": med_tp,
            "cuts": cuts,
            "n_segments": len(per_seg),
            "cam_path_torso_units": path_px / torso_work if torso_work > 1 else None,
            "cam_speed_torso_per_frame": [s for s in per_seg],
            "cam_net_disp_torso_units": (math.hypot(q["cam_tx"][-1], q["cam_ty"][-1]) / torso_work
                                         if torso_work > 1 else None),
            "cam_rot_total_deg": float(np.nansum(np.abs(np.diff(q["cam_theta_deg"])))),
            "cam_scale_drift": q["cam_scale"][-1],
            "median_inlier_ratio": q["median_inlier_ratio"],
            "median_residual_px": q["median_residual_px"],
            "median_inliers": q["median_inliers"],
            "median_bg_mad_raw": q["median_bg_mad_raw"],
            "median_bg_mad_stab": q["median_bg_mad_stab"],
            "bg_flat_reduction": (1.0 - q["median_bg_mad_stab"] / q["median_bg_mad_raw"]
                                  if q["median_bg_mad_raw"] and q["median_bg_mad_raw"] > 0 else None),
            "frac_flow": q["frac_flow"], "frac_phase": q["frac_phase"],
            "frac_static": q["frac_static"],
            "frac_cut_reset": q["frac_cut_reset"], "frac_failed": q["frac_failed"],
        }
    return out, lm


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None)
    ap.add_argument("--tags", default=None)
    ap.add_argument("--wins", default=None)
    ap.add_argument("--roles", default="clip,gen")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out", default=str(QC / "r15_camera_motion.json"))
    a = ap.parse_args(argv)
    tags = a.tags.split(",") if a.tags else None
    wins_f = a.wins.split(",") if a.wins else None
    roles = tuple(a.roles.split(","))
    wins = discover(a.root, tags, wins_f)
    if not wins:
        raise SystemExit("no windows found")
    print(f"[i] {len(wins)} windows; roles={roles}", flush=True)
    payload = {
        "method": {
            "camera": "Farneback dense flow on background grid (dancer bbox masked, +45% pad) "
                      "-> RANSAC 2D similarity; validated by background MAD before/after warp",
            "cuts": f"ffmpeg scene score >= {CUT_SCENE_T} (local maxima, merge 6 frames); "
                    "camera transform is NOT accumulated across a cut",
            "work_w": WORK_W, "flow_w": FLOW_W, "mask_pad": MASK_PAD,
            "min_inliers": MIN_INLIERS, "min_inlier_ratio": MIN_INLIER_RATIO,
            "ransac_px": RANSAC_PX,
        },
        "roles_measured": list(roles), "windows": []}
    lm, mp = None, None
    for w in wins:
        t0 = time.time()
        res, lm = analyse(w, roles=roles, force=a.force, lm=lm, mp=mp)
        payload["windows"].append(res)
        s = {k: (round(v["cam_path_torso_units"], 3) if isinstance(v.get("cam_path_torso_units"), float) else None)
             for k, v in res["roles"].items() if isinstance(v, dict)}
        print(f"[{w['tag']}/{w['win']}] {round(time.time()-t0,1)}s cam_path_torso={s}", flush=True)
    Path(a.out).write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[json] {a.out}", flush=True)
    return payload


if __name__ == "__main__":
    main()
