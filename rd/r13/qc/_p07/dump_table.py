import json

batch_order = ["w04", "wA", "wB", "wC"]
gates = {}
for tag in ["wA", "wB", "wC"]:
    try:
        gates[tag] = json.load(open(f"r13/qc/r04_{tag}_rhythm_gate.json", encoding="utf-8"))
    except Exception as e:
        print("gate missing", tag, e)

lines = []
for tag in batch_order:
    d = json.load(open(f"r13/qc/r04_{tag}_metrics.json", encoding="utf-8"))
    for name, w in d["windows"].items():
        if w.get("status"):
            lines.append(f"{name} MISSING {w['status']}")
            continue
        g = w["pose_gen_vs_guide"]
        c = w["pose_gen_vs_clip"]
        cu = w.get("pose_gen_vs_clip_usable")
        fl = w.get("pose_clip_vs_guide")
        v = w["verdicts"]
        r = w["rhythm_gen_vs_clip"]
        cos = w["costume"]
        meas = w["measurable"]
        aud = w["audio"]
        gate = None
        for gw in gates.get(tag, {}).get("windows", {}).values():
            if gw.get("window") == name or gw.get("tag") == name:
                gate = gw
        lines.append("|".join(str(x) for x in [
            name, w["meta"].get("gen_detect"), meas.get("usable_frac"),
            meas.get("cleaner_bad_frac"),
            round(g["joint_err_torso_units"]["median"], 4),
            round(g["joint_err_torso_units_rigid"]["median"], 4),
            round(g["joint_err_torso_units"]["p95"], 4),
            round(g["angle_err_deg"]["median"], 2),
            round(g["null_block_median"]["z"], 2),
            g["handedness"],
            round(c["joint_err_torso_units_rigid"]["median"], 4),
            (round(cu["joint_err_torso_units_rigid"]["median"], 4) if cu else None),
            (cu["n_frames_scored"] if cu else None),
            (round(fl["joint_err_torso_units_rigid"]["median"], 4) if fl else None),
            v.get("gen_vs_clip_over_ceiling_ratio"),
            v.get("pose_gen_vs_clip_vs_ceiling"),
            r.get("r_best"), (r.get("null") or {}).get("z"), r.get("lag_frames"),
            v.get("rhythm_gen_vs_clip"),
            (round(aud.get("rms_r_zero"), 5) if aud and aud.get("rms_r_zero") is not None else None),
            aud.get("lag_frames") if aud else None,
            v.get("audio_same_track"),
            cos.get("waist_red_median"), cos.get("waist_skin_median"),
            cos.get("waist_red_min_frame"), cos.get("waist_skin_p75"),
            v.get("costume_tier"),
            v.get("identity_frame_to_frame_hist_cosine"),
            (gate.get("cut_free", {}).get("gen_vs_clip") if gate else None),
            (gate.get("cut_free", {}).get("gen_vs_guide") if gate else None),
            (gate.get("cut_free", {}).get("guide_vs_clip") if gate else None),
            (gate.get("gate", {}).get("ratio") if gate else None),
            (gate.get("cut_response", {}).get("r") if gate else None),
            (gate.get("cut_response", {}).get("sign_match") if gate else None),
            (len(gate.get("cuts", [])) if gate else None),
        ]))
print("\n".join(lines))
