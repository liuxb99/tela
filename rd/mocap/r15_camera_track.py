#!/usr/bin/env python
"""R15/R02: estimate the original clip's camera motion and emit a guide-camera path.

Why this exists
---------------
R14 rendered every guide from a *fixed* virtual camera.  The original MV is shot with a
handheld camera that pans, tilts and zooms.  So when qc compares "our dancer" against
"the dancer in the clip" in screen space, part of the measured joint error is not a
mocap error at all - it is the camera.  This tool separates the two: it tracks the
*background* (the dancer is masked out) and writes the cumulative similarity transform
(scale / translation / rotation) per frame.

The guide renderer then applies the inverse of that transform to its virtual camera, so
the guide frames the dancer the same way the original camera does.  Whether that is
actually better is decided by measurement (qc gen-vs-clip), not by this comment.

Method
------
1. MediaPipe selfie segmentation marks the dancer; ORB keypoints inside the person mask
   are discarded, so only background geometry drives the estimate.
2. Frame-to-frame RANSAC similarity (scale + rotation + translation, 4 dof) is
   accumulated; a frame that fails to match enough background points falls back to the
   previous transform (and is recorded as `n_bad`).
3. Cumulative transforms are normalised against the clip's median (scale -> 1.0,
   translation -> 0), then lightly smoothed (5-frame Hann) because a jittery camera in
   the guide makes the diffusion model's framing wobble.

Output JSON (rd/r14/windows/<tag>/<win>/camera.json):
    {fps, frames, src, scale[t], tx[t], ty[t], rot[t], matched[t], n_bad, note}
    - scale > 1  => original camera zoomed IN relative to median framing
    - tx, ty     => normalised image-space shift (x right, y down), relative to median

Usage:
    python r15_camera_track.py --clip <clip.mp4> [-o camera.json]
    python r15_camera_track.py --dirs wA/w301,wB/w402,wB/w502   # batch under rd/r14/windows
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

RD = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WINROOT = os.path.join(RD, 'r14', 'windows')


def smooth(x, k=5):
    if k <= 1 or len(x) < k:
        return np.asarray(x, dtype=np.float64)
    w = np.hanning(k)
    w /= w.sum()
    pad = k // 2
    xp = np.pad(np.asarray(x, dtype=np.float64), pad, mode='edge')
    return np.convolve(xp, w, mode='valid')[:len(x)]


def person_masks(frames_bgr):
    """Boolean dancer masks from MediaPipe selfie segmentation (fallback: None)."""
    try:
        import mediapipe as mp
        seg = mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=1)
    except Exception as e:  # noqa: BLE001
        print('  [seg] unavailable (%s) - falling back to centre box mask' % e, file=sys.stderr)
        out = []
        for f in frames_bgr:
            m = np.zeros(f.shape[:2], bool)
            h, w = m.shape
            m[int(0.08 * h):int(0.97 * h), int(0.22 * w):int(0.78 * w)] = True
            out.append(m)
        return out

    out = []
    for f in frames_bgr:
        rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        res = seg.process(rgb)
        m = res.segmentation_mask > 0.35
        m = cv2.dilate(m.astype(np.uint8), np.ones((9, 9), np.uint8), iterations=2).astype(bool)
        out.append(m)
    seg.close()
    return out


def track(clip, out_path, max_side=960):
    cap = cv2.VideoCapture(clip)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if max(f.shape[:2]) > max_side:
            s = max_side / max(f.shape[:2])
            f = cv2.resize(f, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        frames.append(f)
    cap.release()
    if not frames:
        raise SystemExit('no frames in ' + clip)
    n = len(frames)
    hh, ww = frames[0].shape[:2]
    print('  %s: %d frames %dx%d' % (os.path.basename(clip), n, ww, hh))

    masks = person_masks(frames)
    orb = cv2.ORB_create(nfeatures=2500, fastThreshold=12)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

    def feats(i):
        g = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY)
        kp, des = orb.detectAndCompute(g, None)
        if des is None or len(kp) < 12:
            return np.zeros((0, 2), np.float32), None
        pts = np.float32([k.pt for k in kp]).reshape(-1, 2)
        keep = np.array([not masks[i][min(int(p[1]), hh - 1), min(int(p[0]), ww - 1)] for p in pts])
        return pts[keep], (des[keep] if des is not None else None)

    P, D = [], []
    for i in range(n):
        p, d = feats(i)
        P.append(p)
        D.append(d)

    def estimate(pa, da, pb, db):
        """Similarity mapping points in frame a (pa) -> frame b (pb)."""
        if da is None or db is None or len(pa) < 12 or len(pb) < 12:
            return None, 0
        try:
            knn = bf.knnMatch(da, db, k=2)
        except cv2.error:
            return None, 0
        good = [m[0] for m in knn if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
        if len(good) < 12:
            return None, len(good)
        sa = np.float32([pa[m.queryIdx] for m in good]).reshape(-1, 2)
        sb = np.float32([pb[m.trainIdx] for m in good]).reshape(-1, 2)
        M, inl = cv2.estimateAffinePartial2D(sa, sb, method=cv2.RANSAC,
                                             ransacReprojThreshold=3.0, maxIters=3000,
                                             confidence=0.995)
        if M is None:
            return None, len(good)
        return M, int(inl.sum()) if inl is not None else 0

    # accumulate frame->frame, then chain: X_0 = A_{0->1} ... applied to frame i coords
    step = []
    n_bad = 0
    for i in range(1, n):
        M, ninl = estimate(P[i], D[i], P[i - 1], D[i - 1])
        if M is None or ninl < 10:
            step.append(np.eye(2, 3, dtype=np.float64))
            n_bad += 1
        else:
            step.append(M.astype(np.float64))

    # cumulative transform from frame i to frame 0  (compose in reverse, homogeneous 3x3)
    def hom(M):
        H = np.eye(3)
        H[:2, :] = M
        return H
    cum = [np.eye(3)]
    for i in range(1, n):
        cum.append(cum[-1] @ hom(step[i - 1]))
    cum = np.array([H[:2, :] for H in cum])  # (n, 2, 3)

    s = np.sqrt(np.maximum(cum[:, 0, 0] ** 2 + cum[:, 1, 0] ** 2, 1e-9))
    rot = np.degrees(np.arctan2(cum[:, 1, 0], cum[:, 0, 0]))
    cx, cy = ww / 2.0, hh / 2.0
    # where the current frame's centre lands in frame 0
    tx = cum[:, 0, 2] + cum[:, 0, 0] * cx + cum[:, 0, 1] * cy - cx
    ty = cum[:, 1, 2] + cum[:, 1, 1] * cx + cum[:, 1, 0] * cy - cy
    # affine (no shear) => point mapping is exact for the centre

    s_med = float(np.median(s))
    s_rel = s / max(s_med, 1e-6)
    tx_n = tx / ww
    ty_n = ty / hh
    tx_n = tx_n - float(np.median(tx_n))
    ty_n = ty_n - float(np.median(ty_n))
    rot_n = rot - float(np.median(rot))
    # clamp pathological drift (feature lock-on to a moving foreground object)
    s_rel = np.clip(s_rel, 0.6, 1.7)
    tx_n = np.clip(tx_n, -0.35, 0.35)
    ty_n = np.clip(ty_n, -0.35, 0.35)
    rot_n = np.clip(rot_n, -20.0, 20.0)

    k = 5
    rec = {
        'fps': 24,
        'frames': n,
        'src': os.path.abspath(clip),
        'scale': [round(float(v), 5) for v in smooth(s_rel, k)],
        'tx': [round(float(v), 5) for v in smooth(tx_n, k)],
        'ty': [round(float(v), 5) for v in smooth(ty_n, k)],
        'rot': [round(float(v), 4) for v in smooth(rot_n, k)],
        'n_bad': n_bad,
        'note': ('cumulative background similarity vs frame 0, normalised to the clip median; '
                 'dancer masked out by MediaPipe selfie segmentation; 5-frame Hann smoothing'),
    }
    json.dump(rec, open(out_path, 'w', encoding='utf-8'), indent=1)
    print('  -> %s  zoom %.3f..%.3f  |pan| max %.3f/%.3f  rot %.1f..%.1f  bad=%d'
          % (os.path.basename(out_path), min(rec['scale']), max(rec['scale']),
             max(abs(v) for v in rec['tx']), max(abs(v) for v in rec['ty']),
             min(rec['rot']), max(rec['rot']), n_bad))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--clip')
    ap.add_argument('-o', '--out')
    ap.add_argument('--dirs', help='comma separated <tag>/<win> under rd/r14/windows')
    a = ap.parse_args()
    if a.dirs:
        for d in [x.strip() for x in a.dirs.split(',') if x.strip()]:
            clip = os.path.join(WINROOT, d, 'clip.mp4')
            if not os.path.exists(clip):
                print('skip (no clip):', d)
                continue
            track(clip, os.path.join(WINROOT, d, 'camera.json'))
        return
    if not a.clip:
        raise SystemExit('--clip or --dirs required')
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.clip)), 'camera.json')
    track(a.clip, out)


if __name__ == '__main__':
    main()
