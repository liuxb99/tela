# -*- coding: utf-8 -*-
"""Proof figure: guide joint cloud (handedness-normalized, hip/torso-normalized) laid onto
each generated frame; short yellow hops to the generated clip's own MediaPipe joints = match."""
import os, sys, numpy as np, cv2
os.environ.setdefault("GLOG_minloglevel", "3")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import motion_qc as M
import r04_shot07_qc as Q

FR = [0, 24, 48, 73, 98, 123]
TILE = (448, 252)
MIRROR = [11, 12, 13, 14, 15, 16, 23, 24, 5, 6, 7, 8]  # shoulder/elbow/wrist/hip/eye pairs
UJ = [0, 11, 12, 13, 14, 15, 16, 23, 24]


def hip_torso(lm, W, H):
    sh = np.array([(lm[11, 0] + lm[12, 0]) / 2 * W, (lm[11, 1] + lm[12, 1]) / 2 * H])
    hp = np.array([(lm[23, 0] + lm[24, 0]) / 2 * W, (lm[23, 1] + lm[24, 1]) / 2 * H])
    return hp, float(np.linalg.norm(sh - hp))


def main():
    lm, mp = M.make_landmarker()
    G = M.load_clip(lm, mp, Q.VID["gen"])
    D = M.load_clip(lm, mp, Q.VID["guide"])
    cap = cv2.VideoCapture(str(Q.VID["gen"]))
    tiles = []
    for f in FR:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, fr = cap.read()
        fr = cv2.resize(fr, TILE)
        sx, sy = TILE[0] / G["W"], TILE[1] / G["H"]
        lmg, lmx = D["lms"][f], G["lms"][f]
        errs = []
        if np.isfinite(lmx[0, 0]) and np.isfinite(lmg[0, 0]):
            hg, tg = hip_torso(lmg, D["W"], D["H"])
            hx, tx = hip_torso(lmx, G["W"], G["H"])
            for i in UJ:
                sg = M.SWAP.get(i, i)
                pg = hx + ((np.array([lmg[sg, 0] * D["W"], lmg[sg, 1] * D["H"]]) - hg) / max(tg, 1e-6)) * tx
                px = np.array([lmx[i, 0] * G["W"], lmx[i, 1] * G["H"]])
                a = (int(pg[0] * sx), int(pg[1] * sy))
                b = (int(px[0] * sx), int(px[1] * sy))
                errs.append(float(np.linalg.norm(pg - px) / max(np.mean([tg, tx]), 1e-6)))
                cv2.line(fr, a, b, (0, 255, 255), 2, cv2.LINE_AA)
                cv2.circle(fr, a, 4, (255, 255, 0), -1, cv2.LINE_AA)   # guide (cyan)
                cv2.circle(fr, b, 3, (0, 255, 0), -1, cv2.LINE_AA)     # generated (green)
        cv2.rectangle(fr, (0, 0), (TILE[0], 16), (0, 0, 0), -1)
        msg = f"f{f}  mean joint gap {np.median(errs):.3f} torso = {np.median(errs) * np.mean([tg, tx]):.0f} px" if errs else f"f{f} n/a"
        cv2.putText(fr, msg, (4, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(fr)
    cap.release()
    out = np.hstack(tiles)
    p = Q.QC / "r04_shot07_overlay.png"
    cv2.imwrite(str(p), out)
    print("wrote", p, out.shape,
          "| cyan=guide joints (handedness-normalized), green=generated joints, yellow=gap")


if __name__ == "__main__":
    main()
