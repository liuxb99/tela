"""Pre-flight QC for the w04 windows: the tela renders do not exist yet, so this measures
the *achievable* fidelity — original clip vs the motion guide it was retargeted into.
Whatever the generator does, its gen-vs-clip agreement is capped by this number, and the
motion cleaner's interpolated runs explain part of the gap. Also emits a clip|guide strip
per window so a human can sanity-check the guide before GPU time is spent."""
import sys, pathlib, json, time
import numpy as np
import cv2

RD = pathlib.Path(r"D:\AI-Design\tela-native\rd")
QC = RD / "r13" / "qc"
sys.path.insert(0, str(QC))
import motion_qc as M          # noqa: E402
import r04_w04_qc as Q         # noqa: E402

W04 = RD / "r14" / "windows" / "w04"
SEL = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110]


def discover(root):
    """Any sub-directory holding clip.mp4 + a guide*.mp4 is a window to pre-flight. File names
    differ per batch (guide_shot201_w04.mp4, guide_shot301_wA.mp4, ...), so match by glob."""
    out = []
    for d in sorted(p for p in pathlib.Path(root).iterdir() if p.is_dir()):
        clip = d / "clip.mp4"
        g = sorted(d.glob("guide*.mp4"))
        if clip.exists() and g:
            out.append((d.name, clip, g[0]))
    return out


def strip_rows(path, idxs, w=224, h=126):
    cap = cv2.VideoCapture(str(path))
    rows = {}
    f = 0
    want = set(idxs)
    while cap.isOpened():
        ok, img = cap.read()
        if not ok:
            break
        if f in want:
            rows[f] = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        f += 1
    cap.release()
    return [rows[f] for f in idxs if f in rows]


def main():
    root, tag = W04, "w04"
    for i, a in enumerate(sys.argv[1:]):
        if a == "--dir" and i + 2 <= len(sys.argv[1:]):
            root = pathlib.Path(sys.argv[i + 2])
            tag = root.name
        elif a.startswith("--dir="):
            root = pathlib.Path(a.split("=", 1)[1])
            tag = root.name
        elif a == "--tag" and i + 2 <= len(sys.argv[1:]):
            tag = sys.argv[i + 2]
        elif a.startswith("--tag="):
            tag = a.split("=", 1)[1]
    wins = discover(root)
    if not wins:
        print(f"no window with clip.mp4 + guide*.mp4 under {root}")
        return 2
    print(f"[preflight] root={root} tag={tag} windows={[w[0] for w in wins]}", flush=True)
    lm_mp = M.make_landmarker()
    rng = np.random.default_rng(1234)
    out = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "mode": "guide_preflight",
           "root": str(root), "tag": tag,
           "pose_backend": "MediaPipe PoseLandmarker tasks/IMAGE (pose_landmarker_full.task, CPU)",
           "note": "clip vs guide = the ceiling a generator can reach on gen-vs-clip; guide is the "
                   "motion condition, not a pixel target.",
           "windows": {}}
    blocks = []
    for name, clip_p, guide_p in wins:
        t0 = time.time()
        C = M.load_clip(lm_mp[0], lm_mp[1], clip_p)
        DG = Q.load_clip_robust(lm_mp, guide_p, retry=True)
        print(f"[{name}] clip {C['F']}f det={C['det']:.2f} | guide {DG['F']}f det={DG['det']:.2f} "
              f"(orig {DG['det_orig']:.2f}, +{DG['n_retry_recovered']})", flush=True)
        pc = Q.pose_pair(C, DG, "clip vs guide", Q.UPPER_IDX, DG, rng,
                         freeze=Q.GUIDE_HANDEDNESS_FROZEN)
        rh = Q.rhythm_pair(DG, C, rng)
        clean = {}
        rep = clip_p.parent / "motion_clean_report.json"
        if rep.exists():
            r = json.loads(rep.read_text(encoding="utf-8"))
            clean = {k: r.get(k) for k in ("bad_frac", "action", "yaw_runs", "runs_final",
                                           "root_rate_max_deg", "tilt_max_deg", "bad_root_frames",
                                           "post_root_rate_max_deg")}
            runs = r.get("runs_final") or []
            clean["interpolated_frames"] = sorted({f for a, b in runs for f in range(a, b + 1)})
        # split the pose error by cleaner-interpolated frames
        e = np.array([np.nan if x is None else x for x in pc["per_frame_err"]], float)
        rg = np.array([np.nan if x is None else x for x in pc["per_frame_err_rigid"]], float)
        bad = set(clean.get("interpolated_frames", []))
        keep = np.array([f not in bad for f in range(len(e))])
        win = {"files": {"clip": str(clip_p), "guide": str(guide_p)},
               "clip": {"frames": C["F"], "w": C["W"], "h": C["H"], "det": round(float(C["det"]), 3)},
               "guide": {"frames": DG["F"], "w": DG["W"], "h": DG["H"],
                         "det": round(float(DG["det"]), 3), "det_orig": round(float(DG["det_orig"]), 3),
                         "retry_recovered": DG["n_retry_recovered"]},
               "motion_cleaner": clean,
               "pose_clip_vs_guide": pc,
               "pose_clip_vs_guide_kept_frames": {
                   "n": int(np.isfinite(e[keep]).sum()),
                   "median": round(float(np.nanmedian(e[keep])), 4) if np.isfinite(e[keep]).any() else None,
                   "median_rigid": round(float(np.nanmedian(rg[keep])), 4) if np.isfinite(rg[keep]).any() else None},
               "rhythm_guide_vs_clip": rh,
               "elapsed_s": round(time.time() - t0, 1)}
        out["windows"][name] = win
        print(f"[{name}] clip-vs-guide med={pc['joint_err_torso_units']['median']} "
              f"rigid={pc['joint_err_torso_units_rigid']['median']} "
              f"ang={pc['angle_err_deg']['median']} null={pc['null_block_median']['median']} "
              f"z={pc['null_block_median']['z']} | rhythm r={rh['r_best']} lag={rh['lag_frames']}")

        top = strip_rows(clip_p, SEL)
        bot = strip_rows(guide_p, SEL)
        if top and bot:
            row = np.vstack([np.hstack(top), np.hstack(bot)])
            hdr = np.zeros((40, row.shape[1], 3), np.uint8)
            cv2.putText(hdr, f"{name}: CLIP (top) vs GUIDE (bottom)  frames {SEL}", (12, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            blocks.append(np.vstack([hdr, row]))

    p = QC / f"r04_{tag}_guide_preflight.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    if blocks:
        cv2.imwrite(str(QC / f"r04_{tag}_guide_preflight.png"), np.vstack(blocks))
    print(f"-> {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
