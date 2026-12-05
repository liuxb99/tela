"""w301 clip-vs-guide 'floor' on usable frames only (same mask as the harness).

The preflight number (med 0.5937 / rigid 0.5829) was computed over ALL frames, including the
cleaner-interpolated ones and cinematic close-ups, so it is not comparable with the w04 floors
(which are reported on usable frames). Recompute with the shared mask.
"""
import sys, pathlib
import numpy as np

RD = pathlib.Path(r"D:\AI-Design\tela-native\rd")
sys.path.insert(0, str(RD / "r13" / "qc"))
import motion_qc as M
import r04_w04_qc as Q

W = RD / "r14" / "windows" / "wA" / "w301"
lm_mp = M.make_landmarker()
rng = np.random.default_rng(1234)

C = Q.load_clip_robust(lm_mp, W / "clip.mp4", retry=False)
DG = Q.load_clip_robust(lm_mp, W / "guide_shot301_wA.mp4", retry=True)
print("clip det", round(C["det"], 3), "guide det", round(DG["det"], 3),
      "guide retry recovered", DG.get("n_retry_recovered"))
body = Q.body_in_frame_mask(C)
print("body_in_frame", round(float(body.mean()), 3),
      "strict", round(float(Q.body_in_frame_mask(C, strict=True).mean()), 3))
cle, interp = Q.cleaner_runs(W)
print("cleaner bad_frac", None if cle is None else cle.get("bad_frac"), "interp frames", len(interp))
im = np.zeros(C["F"], bool)
im[np.array(interp, int)] = True
usable = body & ~im
print("usable", int(usable.sum()), round(float(usable.mean()), 3))

for tag, mask in (("all frames", None), ("usable frames", usable)):
    p = Q.pose_pair(C, DG, f"clip vs guide ({tag})", Q.UPPER_IDX, DG, rng,
                    freeze=Q.GUIDE_HANDEDNESS_FROZEN, mask=mask)
    print(f"{tag:14s} med {p['joint_err_torso_units']['median']:.4f} "
          f"rigid {p['joint_err_torso_units_rigid']['median']:.4f} "
          f"p95 {p['joint_err_torso_units']['p95']:.4f} "
          f"ang {p['angle_err_deg']['median']:.2f} "
          f"n {p['joint_err_torso_units']['n']} "
          f"null_med {p['null_block_median']['median']:.4f} z {p['null_block_median']['z']:.2f} "
          f"null_rigid_z {p['null_block_median_rigid']['z']:.2f}")

r = Q.rhythm_pair(C, DG, "clip vs guide")
print("rhythm clip vs guide:", {k: r.get(k) for k in ("r_best", "r_zero", "lag_frames", "status")},
      "null z", (r.get("null") or {}).get("z"))

