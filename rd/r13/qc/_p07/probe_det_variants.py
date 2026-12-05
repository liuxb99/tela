"""Detection-recall experiment on the procedural guides: does a contrast/edge boost
(or a lower confidence floor) recover the mannequin frames that MediaPipe misses?
Only frame-level recall is measured here; landmark accuracy is checked separately."""
import sys, pathlib, json
import numpy as np
import cv2

RD = pathlib.Path(r"D:\AI-Design\tela-native\rd")
sys.path.insert(0, str(RD / "r13" / "qc"))
import motion_qc as M          # noqa: E402
from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions, RunningMode  # noqa: E402
from mediapipe.tasks.python.core.base_options import BaseOptions  # noqa: E402
import mediapipe as mp  # noqa: E402

MODEL = RD / "r13" / "qc" / "models" / "pose_landmarker_full.task"


def mk(conf):
    o = PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(MODEL)),
                              num_poses=1, running_mode=RunningMode.IMAGE,
                              min_pose_detection_confidence=conf,
                              min_pose_presence_confidence=conf,
                              min_tracking_confidence=conf)
    return PoseLandmarker.create_from_options(o)


def variants(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    yield "gray", cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    cl = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(g)
    yield "clahe", cv2.cvtColor(cl, cv2.COLOR_GRAY2BGR)
    yield "inv", cv2.cvtColor(255 - g, cv2.COLOR_GRAY2BGR)
    blur = cv2.GaussianBlur(g, (0, 0), 3)
    sharp = cv2.addWeighted(g, 1.8, blur, -0.8, 0)
    yield "unsharp", cv2.cvtColor(sharp, cv2.COLOR_GRAY2BGR)


def main():
    target = sys.argv[1] if len(sys.argv) > 1 else "guide201"
    if target == "guide201":
        p = RD / "r14" / "windows" / "w04" / "w201" / "guide_shot201_w04.mp4"
    else:
        p = RD / "r14" / "guide_shot07_v1.mp4"
    cap = cv2.VideoCapture(str(p))
    frames = []
    while True:
        ok, img = cap.read()
        if not ok:
            break
        frames.append(img)
    cap.release()
    print(f"{target}: {len(frames)} frames from {p.name}")
    out = {}
    for conf in (0.25, 0.10):
        for name in ("baseline", "gray", "clahe", "inv", "unsharp"):
            det = mk(conf)
            hits = []
            for img in frames:
                v = img if name == "baseline" else dict(variants(img))[name]
                rgb = cv2.cvtColor(v, cv2.COLOR_BGR2RGB)
                r = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                hits.append(bool(r.pose_landmarks))
            det.close()
            out[f"{name}@{conf}"] = round(float(np.mean(hits)), 3)
            print(f"  {name:9s} conf={conf:<4} det={np.mean(hits):.3f}")
    q = RD / "r13" / "qc" / "_p07" / f"probe_{target}_detvariants.json"
    q.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"-> {q}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
