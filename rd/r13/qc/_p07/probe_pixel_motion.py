"""Detection-free rhythm check: per-frame frame-difference motion energy for two videos.
Used as an independent control when pose detection is patchy (aerial/inverted shots)."""
import sys, pathlib, json
import numpy as np
import cv2

RD = pathlib.Path(r"D:\AI-Design\tela-native\rd")


def motion_energy(p, w=320):
    cap = cv2.VideoCapture(str(p))
    prev = None
    e = []
    while True:
        ok, img = cap.read()
        if not ok:
            break
        h = max(1, int(round(w * img.shape[0] / img.shape[1])))
        g = cv2.cvtColor(cv2.resize(img, (w, h)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        if prev is None:
            e.append(0.0)
        else:
            d = np.abs(g - prev)
            e.append(float(d.mean()))
        prev = g
    cap.release()
    return np.array(e)


def corr_lag(a, b, maxlag=12):
    a = (a - a.mean()) / (a.std() + 1e-9)
    b = (b - b.mean()) / (b.std() + 1e-9)
    best = (-9, 0)
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    for lag in range(-maxlag, maxlag + 1):
        if lag < 0:
            x, y = a[-lag:], b[:n + lag]
        elif lag > 0:
            x, y = a[:n - lag], b[lag:]
        else:
            x, y = a, b
        if min(len(x), len(y)) < 8:
            continue
        r = float(np.corrcoef(x[:min(len(x), len(y))], y[:min(len(x), len(y))])[0, 1])
        if r > best[0]:
            best = (r, lag)
    return best


def main():
    pairs = [
        ("w201 clip vs guide", RD / "r14/windows/w04/w201/clip.mp4", RD / "r14/windows/w04/w201/guide_shot201_w04.mp4"),
        ("shot07 source vs guide", RD / "r11/shots/07_job-1795135861169233/source.mp4", RD / "r14/guide_shot07_v1.mp4"),
        ("shot07 source vs gen", RD / "r11/shots/07_job-1795135861169233/source.mp4", RD / "r14/tela_shot07_r02.mp4"),
    ]
    out = {}
    for name, a, b in pairs:
        if not (a.exists() and b.exists()):
            print(f"skip {name} (missing)")
            continue
        ea, eb = motion_energy(a), motion_energy(b)
        r, lag = corr_lag(ea, eb)
        r0 = float(np.corrcoef(ea[:min(len(ea), len(eb))], eb[:min(len(ea), len(eb))])[0, 1])
        out[name] = {"frames": [len(ea), len(eb)], "r_best": round(r, 4), "lag_frames": lag,
                     "r_zero": round(r0, 4),
                     "std_ratio": round(float(eb.std() / (ea.std() + 1e-9)), 3)}
        print(name, out[name])
    p = RD / "r13" / "qc" / "_p07" / "probe_pixel_motion.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"-> {p}")


if __name__ == "__main__":
    main()
