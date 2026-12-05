# -*- coding: utf-8 -*-
"""Quick feasibility probe for R04 shot07: can MediaPipe track the procedural guide
mannequin and the generated clip? Saves skeleton-overlay strips for visual check."""
import os, sys, pathlib
os.environ.setdefault("GLOG_minloglevel", "3")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, r"D:\AI-Design\tela-native\rd\r13\qc")
import numpy as np
import cv2
import motion_qc as M

RD = M.RD
OUT = RD / "r13" / "qc" / "_p07"
OUT.mkdir(parents=True, exist_ok=True)
VIDS = {
    "gen_r14": RD / "r14" / "tela_shot07_r02.mp4",
    "guide_r14": RD / "r14" / "guide_shot07_v1.mp4",
    "src_r11": RD / "r11" / "shots" / "07_job-1795135861169233" / "source.mp4",
    "gen_r11": RD / "r11" / "shots" / "07_job-1795135861169233" / "out_r11.mp4",
}


def overlay(video, lms, W, H, picks, path, tag):
    cap = cv2.VideoCapture(str(video))
    tiles = []
    for f in picks:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, fr = cap.read()
        if not ok:
            break
        fr = cv2.resize(fr, (448, 256))
        if f < len(lms) and not np.isnan(lms[f][0, 0]):
            pts = {i: (int(lms[f][i, 0] * 448), int(lms[f][i, 1] * 256)) for i in range(33)}
            for a, b in M.SKEL:
                cv2.line(fr, pts[a], pts[b], (0, 255, 0), 2, cv2.LINE_AA)
            for i in pts:
                cv2.circle(fr, pts[i], 3, (0, 200, 255), -1)
        cv2.putText(fr, f"{tag} f{f}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        tiles.append(fr)
    cap.release()
    if tiles:
        cv2.imwrite(str(path), np.hstack(tiles))
        print("wrote", path)


lm, mp = M.make_landmarker()
picks = [0, 31, 61, 91, 123]
for tag, p in VIDS.items():
    lms, gray, W, H, F, fps = M.extract_video(lm, mp, p)
    det = np.mean(~np.isnan(lms[:, 0, 0]))
    ang, pos, aok, pok = M.build_features(lms, W, H)
    v = M.valid_mask(lms)
    print(f"{tag}: {F}f {W}x{H} detect={det:.2f} upper_valid={v.mean():.2f} "
          f"ang_cov={aok.mean():.2f} pos_cov={pok.mean():.2f}")
    overlay(p, lms, W, H, picks, OUT / f"skel_{tag}.png", tag)
