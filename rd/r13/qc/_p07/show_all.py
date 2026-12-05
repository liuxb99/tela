import json

for tag in ["w04", "wA", "wB", "wC"]:
    p = f"r13/qc/r04_{tag}_metrics.json"
    try:
        d = json.load(open(p, encoding="utf-8"))
    except Exception as e:
        print("==", tag, "MISSING", e)
        continue
    print("==", tag, "elapsed", d.get("elapsed_s"))
    for name, w in d["windows"].items():
        if w.get("status"):
            print(name, "status", w["status"])
            continue
        g = w["pose_gen_vs_guide"]
        c = w["pose_gen_vs_clip"]
        cu = w.get("pose_gen_vs_clip_usable")
        fl = w.get("pose_clip_vs_guide")
        v = w["verdicts"]
        r = w["rhythm_gen_vs_clip"]
        cos = w["costume"]
        g2g = (f"med={g['joint_err_torso_units']['median']:.4f} "
               f"rig={g['joint_err_torso_units_rigid']['median']:.4f} "
               f"z={g['null_block_median']['z']:.2f} hand={g['handedness']}")
        g2c = f"rig={c['joint_err_torso_units_rigid']['median']:.4f} hand={c['handedness']}"
        floor = fl["joint_err_torso_units_rigid"]["median"] if fl else None
        cu_s = (f"{cu['joint_err_torso_units_rigid']['median']:.4f}"
                f"({cu['n_frames_scored']})" if cu else None)
        print(f"{name} g2g {g2g} | g2c {g2c} usable={cu_s} floor={floor}"
              f" ratio={v.get('gen_vs_clip_over_ceiling_ratio')}"
              f" ceil={v.get('pose_gen_vs_clip_vs_ceiling')}"
              f" | rhythm r={r.get('r_best')} z={(r.get('null') or {}).get('z')}"
              f" | cost={cos.get('waist_red_median')}/{cos.get('waist_skin_median')}"
              f" {v.get('costume_tier')}"
              f" | id={v.get('identity_frame_to_frame_hist_cosine')}"
              f" det={w['meta'].get('gen_detect')}"
              f" usable_frac={w['measurable'].get('usable_frac')}")
