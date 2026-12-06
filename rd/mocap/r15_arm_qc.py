#!/usr/bin/env python
"""R15/R09: did the quantised checkpoint change the *motion and look*, or only the speed?

Every arm in r15_perf_matrix.py shares prompt / seed / refs / steps / size / frames, so the
only variable is the checkpoint.  A speed win is worthless if the dance drifts, so this
script measures, per arm clip:

  listening/geometry   ffprobe: frames, w x h, duration, audio track
  sharpness            mean Laplacian variance over sampled frames (higher = crisper)
  costume              waist-band redness / skin ratio (same idea as r13/qc/probe_waist.py)
  pose vs baseline     MediaPipe 33 landmarks, torso-normalised, compared frame-by-frame to
                       the int8 baseline arm on joints that are visible in BOTH clips
  face-region change   mean abs diff of the head box against the baseline (identity drift)

Output: r15/perf/arm_qc.json + a markdown table on stdout.

Usage:
    python r15_arm_qc.py [--baseline base_1344] [--glob "*.mp4"]
"""
import argparse
import glob
import json
import os
import subprocess

import cv2
import numpy as np

RD = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PERF = os.path.join(RD, 'r15', 'perf')
TASK = os.path.join(RD, 'r13', 'qc', 'models', 'pose_landmarker_full.task')
SAMPLE = 16


def probe(path):
    out = subprocess.run(['ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0',
                          '-show_entries', 'stream=nb_read_frames,width,height',
                          '-show_entries', 'format=duration',
                          '-of', 'json', path], capture_output=True, text=True,
                         encoding='utf-8', errors='replace')
    j = json.loads(out.stdout or '{}')
    st = (j.get('streams') or [{}])[0]
    has_audio = bool(subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'a:0',
                                     '-show_entries', 'stream=index', '-of', 'csv=p=0', path],
                                    capture_output=True, text=True).stdout.strip())
    return {'frames': int(st.get('nb_read_frames') or 0), 'w': st.get('width'),
            'h': st.get('height'), 'dur': round(float(j.get('format', {}).get('duration') or 0), 4),
            'audio': has_audio}


def read_frames(path, idxs):
    cap = cv2.VideoCapture(path)
    out = {}
    i = 0
    want = set(idxs)
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i in want:
            out[i] = f
        i += 1
    cap.release()
    return out, i


def sharpness(frames):
    vals = []
    for f in frames.values():
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        vals.append(float(cv2.Laplacian(g, cv2.CV_64F).var()))
    return round(float(np.mean(vals)), 2), round(float(np.median(vals)), 2)


def costume(f):
    """Midriff band in HSV, the same colour rules r13/qc/probe_waist.py uses.

    The first version of this function used raw RGB thresholds and called lit red/gold fabric
    "skin" (a 0.47 skin share on a clip whose measured waist red was 0.68) — HSV separates the
    two properly: red = hue within +-25 deg of the red axis and high saturation, skin = the
    narrow 5-45 deg / mid-saturation band.
    """
    h, w = f.shape[:2]
    band = f[int(0.45 * h):int(0.70 * h), int(0.33 * w):int(0.67 * w)]
    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0].astype(np.float32) * 2.0      # OpenCV 0-179 -> 0-359 deg
    sat = hsv[:, :, 1].astype(np.float32) / 255.0
    val = hsv[:, :, 2].astype(np.float32) / 255.0
    red = ((hue <= 25) | (hue >= 335)) & (sat >= 0.70) & (val >= 0.15)
    skin = (hue >= 5) & (hue <= 45) & (sat >= 0.20) & (sat <= 0.60) & (val >= 0.35)
    return round(float(red.mean()), 3), round(float(skin.mean()), 3)


def poses(path, idxs):
    import mediapipe as mp
    from mediapipe.tasks import python as mpp
    from mediapipe.tasks.python import vision
    lm = vision.PoseLandmarker.create_from_options(
        vision.PoseLandmarkerOptions(
            base_options=mpp.BaseOptions(model_asset_path=TASK),
            running_mode=vision.RunningMode.VIDEO, num_poses=1,
            min_pose_detection_confidence=0.4, min_pose_presence_confidence=0.4,
            min_tracking_confidence=0.4))
    cap = cv2.VideoCapture(path)
    got, i = {}, 0
    want = set(idxs)
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i in want:
            r = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,
                                             data=cv2.cvtColor(f, cv2.COLOR_BGR2RGB)), int(i * 1000 / 24))
            if r.pose_landmarks:
                p = r.pose_landmarks[0]
                got[i] = {'xy': np.array([[q.x, q.y] for q in p], float),
                          'vis': np.array([q.visibility for q in p], float)}
        i += 1
    cap.release()
    lm.close()
    return got


def torso_norm(xy):
    sh = (xy[11] + xy[12]) / 2.0
    hp = (xy[23] + xy[24]) / 2.0
    t = np.linalg.norm(sh - hp)
    return (xy - sh) / max(t, 1e-6)


def compare(a, b):
    """Mean landmark distance (torso units) on landmarks visible in both."""
    both = [k for k in a if k in b]
    if not both:
        return None, 0
    ds = []
    for k in both:
        vis = (a[k]['vis'] > 0.5) & (b[k]['vis'] > 0.5)
        if vis.sum() < 8:
            continue
        pa, pb = torso_norm(a[k]['xy'])[vis], torso_norm(b[k]['xy'])[vis]
        ds.append(float(np.mean(np.linalg.norm(pa - pb, axis=1))))
    if not ds:
        return None, 0
    return round(float(np.median(ds)), 4), len(ds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--baseline', default='base_1344')
    ap.add_argument('--glob', default='*.mp4')
    a = ap.parse_args()
    files = sorted(p for p in glob.glob(os.path.join(PERF, a.glob)) if 'smoke' not in p)
    if not files:
        raise SystemExit('no clips in ' + PERF)
    base_path = os.path.join(PERF, a.baseline + '.mp4')
    base_probe = probe(base_path) if os.path.exists(base_path) else None
    idxs = [int(round(k * (base_probe['frames'] - 1) / (SAMPLE - 1))) for k in range(SAMPLE)] \
        if base_probe else list(range(16))
    base_frames, _ = read_frames(base_path, idxs)
    base_poses = poses(base_path, idxs)

    rows = []
    for p in files:
        name = os.path.splitext(os.path.basename(p))[0]
        pr = probe(p)
        frames, n = read_frames(p, idxs)
        sh_mean, sh_med = sharpness(frames)
        cos = [costume(f) for f in frames.values()]
        red = round(float(np.mean([c[0] for c in cos])), 3)
        skin = round(float(np.mean([c[1] for c in cos])), 3)
        ps = poses(p, idxs)
        motion, nj = compare(ps, base_poses) if name != a.baseline else (0.0, 0)
        # head-box drift vs baseline (identity-ish, tolerant to pose)
        hd = []
        for k in idxs:
            if k in ps and k in base_poses:
                ha = ps[k]['xy'][0:11].mean(axis=0)
                hb = base_poses[k]['xy'][0:11].mean(axis=0)
                hd.append(float(np.linalg.norm(torso_norm(ps[k]['xy'])[0] -
                                               torso_norm(base_poses[k]['xy'])[0])))
        row = {'name': name, 'wall_s': None, 'probe': pr, 'sharp_mean': sh_mean,
               'sharp_med': sh_med, 'waist_red': red, 'waist_skin': skin,
               'motion_vs_base': motion, 'n_frames_compared': nj,
               'head_drift_median': round(float(np.median(hd)), 4) if hd else None,
               'pose_detected': len(ps)}
        arms = json.load(open(os.path.join(PERF, 'arms.json'), encoding='utf-8')) \
            if os.path.exists(os.path.join(PERF, 'arms.json')) else []
        for r in arms:
            if r.get('name') == name:
                row['wall_s'] = r.get('wall_s')
                row['dit_s'] = round((r.get('sample_ms') or 0) / 1000.0, 1)
                row['enc_s'] = round((r.get('encode_ms') or 0) / 1000.0, 1)
        rows.append(row)
        print('%-12s %s  sharp %.0f  red %.3f skin %.3f  motion_vs_base %s' %
              (name, '%dx%d/%df' % (pr['w'] or 0, pr['h'] or 0, pr['frames']),
               sh_mean, red, skin, motion), flush=True)

    json.dump(rows, open(os.path.join(PERF, 'arm_qc.json'), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)
    print('\n| arm | wall s | DiT s | enc s | sharp | waist red | waist skin | motion vs base (torso) |')
    print('|---|---|---|---|---|---|---|---|')
    for r in rows:
        print('| %s | %s | %s | %s | %.0f | %.3f | %.3f | %s |' %
              (r['name'], r['wall_s'], r.get('dit_s'), r.get('enc_s'), r['sharp_mean'],
               r['waist_red'], r['waist_skin'], r['motion_vs_base']))
    print('\n-> %s' % os.path.join(PERF, 'arm_qc.json'))


if __name__ == '__main__':
    main()
