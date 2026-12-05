# -*- coding: utf-8 -*-
import json, pathlib
p = pathlib.Path(r"D:\AI-Design\tela-native\rd\r13\qc\r04_shot07_metrics.json")
d = json.loads(p.read_text(encoding="utf-8"))
print("detect:", d["meta"]["pose_detect_rate"])
print("\nVERDICTS:", d["verdicts"])
print("\n== metric1")
for k, r in d["metric1_pose_fidelity"].items():
    nz = r["null_block_median"]
    print(f"{k}: jd_med={r['joint_err_torso_units']['median']} p95={r['joint_err_torso_units']['p95']} "
          f"px={r['joint_err_px']['median']} ang={r['angle_err_deg']['median']} "
          f"nullmed={nz['median']} nullp5={nz['p5']} z={nz['z']} p={nz['p_perm']} rev={r['reversed_median']}")
    print("   per-joint:", r["per_joint_median_torso"])
print("\n== metric2")
for grp, rr in d["metric2_rhythm"].items():
    for c, r in rr.items():
        print(f"{grp} {c}: lag={r['lag_frames']}f ({r['lag_ms']}ms) rbest={r['r_best']} r0={r['r_zero']} "
              f"null={r['null']['mean']}±{r['null']['std']} z={r['null']['z']}")
print("\n== metric3")
a = d["metric3_audio"]
for k, v in a.items():
    print(" ", k, v)
print("\n== metric4")
for k, v in d["metric4_identity"].items():
    print(" ", k, v)
