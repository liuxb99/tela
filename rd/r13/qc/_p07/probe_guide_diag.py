"""Diagnose a w04 guide: per-frame detection, character size, contrast, and whether the
failure is framing (too small / cut) or the render itself."""
import sys, pathlib, json
import numpy as np

RD = pathlib.Path(r"D:\AI-Design\tela-native\rd")
sys.path.insert(0, str(RD / "r13" / "qc"))
import motion_qc as M          # noqa: E402
import r04_w04_qc as Q         # noqa: E402


def main():
    idx = sys.argv[1] if len(sys.argv) > 1 else "201"
    d = RD / "r14" / "windows" / "w04" / f"w{idx}"
    paths = {"guide": d / f"guide_shot{idx}_w04.mp4", "clip": d / "clip.mp4"}
    lm_mp = M.make_landmarker()
    out = {}
    for role, p in paths.items():
        if not p.exists():
            print(f"{role}: missing {p}")
            continue
        c = M.load_clip(lm_mp[0], lm_mp[1], p)
        H, W = c["H"], c["W"]
        lms = c["lms"]
        ok = np.array([not np.isnan(l[0, 0]) for l in lms])
        hgt = []
        for f in range(c["F"]):
            l = lms[f]
            if np.isnan(l[0, 0]):
                hgt.append(np.nan)
                continue
            vis = l[:, 3] > 0.4
            if vis.sum() < 4:
                hgt.append(np.nan)
                continue
            hgt.append(float(np.nanmax(l[vis, 1]) - np.nanmin(l[vis, 1])) * H)
        hgt = np.array(hgt)
        frames = list(range(c["F"]))
        # greyscale contrast of the guide video's middle band
        cap = Q.cv2.VideoCapture(str(p))
        mids = []
        while True:
            ret, img = cap.read()
            if not ret:
                break
            g = Q.cv2.cvtColor(img, Q.cv2.COLOR_BGR2GRAY)
            mids.append(float(g.std()))
        cap.release()
        out[role] = {
            "frames": c["F"], "w": W, "h": H, "det_rate": round(float(ok.mean()), 3),
            "det_frames_missing": [f for f, o in zip(frames, ok) if not o][:40],
            "n_missing": int((~ok).sum()),
            "bbox_h_px": {"median": round(float(np.nanmedian(hgt)), 1) if np.isfinite(hgt).any() else None,
                          "p10": round(float(np.nanpercentile(hgt, 10)), 1) if np.isfinite(hgt).any() else None,
                          "p90": round(float(np.nanpercentile(hgt, 90)), 1) if np.isfinite(hgt).any() else None},
            "bbox_h_frac_of_frame": round(float(np.nanmedian(hgt) / H), 3) if np.isfinite(hgt).any() else None,
            "gray_std_median": round(float(np.median(mids)), 2) if mids else None,
        }
        print(role, json.dumps(out[role], ensure_ascii=False))
    p = RD / "r13" / "qc" / "_p07" / f"probe_w{idx}_guide_diag.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"-> {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
