import json

gates = {}
for tag in ["wA", "wB", "wC"]:
    gates[tag] = json.load(open(f"r13/qc/r04_{tag}_rhythm_gate.json", encoding="utf-8"))

rows = []
for tag in ["w04", "wA", "wB", "wC"]:
    d = json.load(open(f"r13/qc/r04_{tag}_metrics.json", encoding="utf-8"))
    for name, w in d["windows"].items():
        if w.get("status"):
            continue
        g = w["pose_gen_vs_guide"]
        c = w["pose_gen_vs_clip"]
        cu = w.get("pose_gen_vs_clip_usable") or {}
        fl = w.get("pose_clip_vs_guide") or {}
        v = w["verdicts"]
        r = w["rhythm_gen_vs_clip"]
        cst = w["costume"]
        aud = w["audio"]
        gw = gates.get(tag, {}).get("windows", {}).get(name, {})
        rows.append({
            "win": name, "batch": tag,
            "gen_det": w["meta"].get("gen_detect_rate") or w["meta"].get("det"),
            "usable": w["measurable"].get("usable_frac"),
            "cleaner": w["measurable"].get("cleaner_bad_frac"),
            "g2g_med": g["joint_err_torso_units"]["median"],
            "g2g_rigid": g["joint_err_torso_units_rigid"]["median"],
            "g2g_p95": g["joint_err_torso_units"]["p95"],
            "g2g_ang": g["angle_err_deg"]["median"],
            "g2g_z": g["null_block_median"]["z"],
            "hand": g["handedness"],
            "g2c_rigid_usable": cu.get("joint_err_torso_units_rigid", {}).get("median"),
            "g2c_n": cu.get("n_frames_scored"),
            "floor_all": fl.get("joint_err_torso_units_rigid", {}).get("median"),
            "ratio": v.get("gen_vs_clip_over_ceiling_ratio"),
            "ceiling": v.get("pose_gen_vs_clip_vs_ceiling"),
            "rhythm_r": r.get("r_best"), "rhythm_lag": r.get("lag_frames"),
            "rhythm_z": (r.get("null") or {}).get("z"),
            "audio_r": aud.get("rms_r_zero") if aud else None,
            "cost_red": cst.get("waist_red_median"), "cost_skin": cst.get("waist_skin_median"),
            "cost_minred": cst.get("waist_red_min_frame"),
            "cost_valid": cst.get("n_valid_frames"), "cost_total": cst.get("n"),
            "cost_tier": v.get("costume_tier"),
            "id_f2f": v.get("identity_frame_to_frame_hist_cosine"),
            "cf_gc": gw.get("cut_free", {}).get("gen_vs_clip"),
            "cf_gg": gw.get("cut_free", {}).get("gen_vs_guide"),
            "cf_uc": gw.get("cut_free", {}).get("guide_vs_clip"),
            "full_gc": gw.get("full_window", {}).get("gen_vs_clip"),
            "full_gg": gw.get("full_window", {}).get("gen_vs_guide"),
            "full_uc": gw.get("full_window", {}).get("guide_vs_clip"),
            "cuts": len(gw.get("cuts", [])),
            "cutresp_r": gw.get("cut_response", {}).get("r"),
            "cutresp_sign": gw.get("cut_response", {}).get("sign_match"),
            "gate_ratio": gw.get("gate_ratio"),
        })

print(json.dumps(rows, indent=1, ensure_ascii=False))
print("\n=== markdown ===")
print("| window | gen det | usable | cleaner | gen->guide med (z) | rigid | p95 | ang | hand | "
      "gen->clip rigid (n) | floor all | ratio | vs ceiling | rhythm r @lag (z) | audio r | "
      "costume red/skin (min red, valid) | tier | id f2f |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in rows:
    print(f"| {r['win']} | {r['gen_det']} | {r['usable']} | {r['cleaner']} | "
          f"{r['g2g_med']} ({r['g2g_z']}) | {r['g2g_rigid']} | {r['g2g_p95']} | {r['g2g_ang']} | {r['hand']} | "
          f"{r['g2c_rigid_usable']} ({r['g2c_n']}) | {r['floor_all']} | {r['ratio']} | {r['ceiling']} | "
          f"{r['rhythm_r']} @{r['rhythm_lag']} ({r['rhythm_z']}) | {r['audio_r']} | "
          f"{r['cost_red']}/{r['cost_skin']} ({r['cost_minred']}, {r['cost_valid']}/{r['cost_total']}) | "
          f"{r['cost_tier']} | {r['id_f2f']} |")
