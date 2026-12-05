"""Do the missed frames recover under a 180-degree rotation retry? Upside-down aerial
shots are a known MediaPipe blind spot; both the source MV and the guide have them."""
import sys, pathlib, json
import numpy as np

RD = pathlib.Path(r"D:\AI-Design\tela-native\rd")
sys.path.insert(0, str(RD / "r13" / "qc"))
import motion_qc as M          # noqa: E402
import cv2                    # noqa: E402


def main():
    idx = sys.argv[1] if len(sys.argv) > 1 else "201"
    d = RD / "r14" / "windows" / "w04" / f"w{idx}"
    files = {"guide": d / f"guide_shot{idx}_w04.mp4", "clip": d / "clip.mp4"}
    lm, mp = M.make_landmarker()
    res = {}
    for role, p in files.items():
        if not p.exists():
            continue
        cap = cv2.VideoCapture(str(p))
        orig_ok, rot_ok, rot_only = [], [], []
        f = 0
        while True:
            okf, img = cap.read()
            if not okf:
                break
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            r1 = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            a = bool(r1.pose_landmarks)
            b = False
            if not a:
                img2 = cv2.rotate(img, cv2.ROTATE_180)
                rgb2 = cv2.cvtColor(img2, cv2.COLOR_BGR2RGB)
                r2 = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb2))
                b = bool(r2.pose_landmarks)
            orig_ok.append(a)
            rot_ok.append(a or b)
            rot_only.append((not a) and b)
            f += 1
        cap.release()
        res[role] = {"frames": f,
                     "det_orig": round(float(np.mean(orig_ok)), 3),
                     "det_with_180_retry": round(float(np.mean(rot_ok)), 3),
                     "recovered_frames": [i for i, x in enumerate(rot_only) if x],
                     "n_recovered": int(sum(rot_only))}
        print(role, json.dumps(res[role], ensure_ascii=False))
    p = RD / "r13" / "qc" / "_p07" / f"probe_w{idx}_rot180.json"
    p.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"-> {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
