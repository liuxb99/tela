#!/usr/bin/env python
"""R15/R02: per-frame "can this frame be trusted as body motion?" mask from the CLIP itself.

Why: the B/C dance blocks interleave close-ups (face, eyes, hands).  GVHMR still emits a
skeleton for those frames - it has to - but it is guessing.  Feeding those guesses into the
guide either makes the mannequin jump or, after interpolation, makes it drift away from the
original.  Measuring "how far is our dancer from the original" on such frames is not a mocap
verdict, it is a content verdict.

This tool answers the content question with MediaPipe PoseLandmarker:
    full_body = both ankles + both knees + both hips + both shoulders + both wrists visible
                (visibility >= 0.5) and the ankle->head span >= 0.45 of frame height
    present   = the pose model found a person at all

Output: <window>/body_valid.json
    {fps, frames, present[t], full_body[t], torso_px[t], head_y[t], ankle_y[t],
     full_body_rate, note}

r14_mocap_clean.py --valid-mask reads it and treats full_body==0 frames as untrusted
(HOLD, never blend), so the guide keeps the last trustworthy pose instead of averaging two
unrelated guesses.

Usage:
    python r15_body_valid.py --dirs wB/w402,wC/w502        # under rd/r14/windows
    python r15_body_valid.py --clip <clip.mp4> [-o out.json]
"""
import argparse
import json
import os

import cv2
import numpy as np

RD = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WINROOT = os.path.join(RD, 'r14', 'windows')

# SMPL 22-joint order used by motion.json / the mannequin rig, mapped to MediaPipe indices.
SMPL_JOINTS = ['pelvis', 'left_hip', 'right_hip', 'spine1', 'left_knee', 'right_knee', 'spine2',
               'left_ankle', 'right_ankle', 'spine3', 'left_foot', 'right_foot', 'neck',
               'left_collar', 'right_collar', 'head', 'left_shoulder', 'right_shoulder',
               'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist']
JOINT_SRC = {
    'pelvis': [23, 24], 'left_hip': [23], 'right_hip': [24], 'spine1': [23, 24],
    'left_knee': [25], 'right_knee': [26], 'spine2': [11, 12], 'left_ankle': [27],
    'right_ankle': [28], 'spine3': [11, 12], 'left_foot': [31], 'right_foot': [32],
    'neck': [11, 12], 'left_collar': [11], 'right_collar': [12], 'head': [0],
    'left_shoulder': [11], 'right_shoulder': [12], 'left_elbow': [13], 'right_elbow': [14],
    'left_wrist': [15], 'right_wrist': [16],
}

L_ANK, R_ANK = 27, 28
L_KNEE, R_KNEE = 25, 26
L_HIP, R_HIP = 23, 24
L_SHO, R_SHO = 11, 12
L_WR, R_WR = 15, 16
NOSE = 0
REQ = [L_ANK, R_ANK, L_KNEE, R_KNEE, L_HIP, R_HIP, L_SHO, R_SHO, L_WR, R_WR]


def analyse(clip, out_path):
    import mediapipe as mp
    from mediapipe.tasks import python as mpp
    from mediapipe.tasks.python import vision

    here = os.path.dirname(os.path.abspath(__file__))
    task = None
    for cand in [os.path.join(here, 'pose_landmarker_full.task'),
                 os.path.join(RD, 'r13', 'qc', 'models', 'pose_landmarker_full.task')]:
        if os.path.exists(cand):
            task = cand
            break
    if not task:
        raise SystemExit('pose_landmarker_full.task not found (looked in mocap/ and r13/qc/)')

    lm = vision.PoseLandmarker.create_from_options(
        vision.PoseLandmarkerOptions(
            base_options=mpp.BaseOptions(model_asset_path=task),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1, min_pose_detection_confidence=0.4,
            min_pose_presence_confidence=0.4, min_tracking_confidence=0.4))

    cap = cv2.VideoCapture(clip)
    present, full, span, jvis = [], [], [], []
    h = w = 0
    i = 0
    fps = 24
    while True:
        ok, f = cap.read()
        if not ok:
            break
        h, w = f.shape[:2]
        res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,
                                           data=cv2.cvtColor(f, cv2.COLOR_BGR2RGB)),
                                  int(i * 1000 / fps))
        i += 1
        if not res.pose_landmarks:
            present.append(0)
            full.append(0)
            span.append(0.0)
            jvis.append([0.0] * len(SMPL_JOINTS))
            continue
        p = res.pose_landmarks[0]
        vis = {k: float(p[k].visibility) for k in REQ + [NOSE]}
        ys = [(p[L_ANK].y + p[R_ANK].y) / 2.0, (p[NOSE].y)]
        hspan = abs(ys[0] - ys[1])
        ok_body = all(vis[k] >= 0.5 for k in REQ) and hspan >= 0.45
        present.append(1)
        full.append(1 if ok_body else 0)
        span.append(float(hspan))
        # min visibility over the supporting landmarks: a joint is only trusted when every
        # landmark that defines it is actually visible in the clip
        jvis.append([round(min(float(p[k].visibility) for k in JOINT_SRC[nm]), 3)
                     for nm in SMPL_JOINTS])
    cap.release()
    lm.close()

    n = len(present)
    if n == 0:
        raise SystemExit('no frames: ' + clip)
    rate = float(np.mean(full))
    rec = {'fps': fps, 'frames': n, 'src': os.path.abspath(clip),
           'present': present, 'full_body': full,
           'body_span': [round(v, 4) for v in span],
           'full_body_rate': round(rate, 4), 'present_rate': round(float(np.mean(present)), 4),
           'joints': SMPL_JOINTS, 'joint_vis': jvis,
           'note': ('full_body requires ankles/knees/hips/shoulders/wrists visibility>=0.5 and '
                    'nose->ankle span >= 0.45 frame height; untrusted frames are HOLD-filled by '
                    'r14_mocap_clean.py --valid-mask')}
    json.dump(rec, open(out_path, 'w', encoding='utf-8'), indent=1)
    print('  %s: %d frames, present %.2f, full_body %.2f -> %s'
          % (os.path.basename(os.path.dirname(out_path)), n, rec['present_rate'], rate,
             os.path.basename(out_path)))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--clip')
    ap.add_argument('-o', '--out')
    ap.add_argument('--dirs')
    a = ap.parse_args()
    if a.dirs:
        for d in [x.strip() for x in a.dirs.split(',') if x.strip()]:
            clip = os.path.join(WINROOT, d, 'clip.mp4')
            if not os.path.exists(clip):
                print('skip (no clip):', d)
                continue
            analyse(clip, os.path.join(WINROOT, d, 'body_valid.json'))
        return
    if not a.clip:
        raise SystemExit('--clip or --dirs required')
    analyse(a.clip, a.out or os.path.join(os.path.dirname(os.path.abspath(a.clip)), 'body_valid.json'))


if __name__ == '__main__':
    main()
