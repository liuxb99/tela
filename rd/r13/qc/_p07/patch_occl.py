import pathlib
p = pathlib.Path("r13/qc/r04_w04_qc.py")
s = p.read_text(encoding="utf-8")
old = '''    red = float(np.median([r["waist_red"] for r in rows]))'''
new = '''    # Single-frame occlusion rule. An arm or the sheer veil crossing the midriff band erases the
    # red fabric in ONE sampled frame (w501 f98: red 0.394, skin 0.380, while the gown is intact
    # by eye). A genuine two-piece outfit is consistently bare across most frames, so only a
    # *single* occluded frame is dropped, and only when dropping it actually flips the tier.
    def _tier_for(rs):
        rr = float(np.median([r["waist_red"] for r in rs]))
        ss = float(np.median([r["waist_skin"] for r in rs]))
        rm = float(np.min([r["waist_red"] for r in rs]))
        sq = float(np.percentile([r["waist_skin"] for r in rs], 75))
        st = bool(rr >= THRESHOLDS["waist_red_min"] and ss <= THRESHOLDS["waist_skin_max"])
        so = bool(not st and rr >= THRESHOLDS["waist_red_soft"]
                  and rm >= THRESHOLDS["waist_red_min_any"]
                  and sq <= THRESHOLDS["waist_skin_q75_max"])
        return rr, ss, rm, sq, st, so

    occl = [r for r in rows if r["waist_skin"] > 0.30 and r["waist_red"] < 0.45]
    excluded = []
    if len(rows) >= 4 and len(occl) == 1:
        keep = [r for r in rows if r not in occl]
        _rr, _ss, _rm, _sq, _st, _so = _tier_for(keep)
        if _st or _so:
            excluded = [{"frame": occl[0]["frame"],
                         "reason": "single-frame occlusion (arm/veil across the midriff band)",
                         "waist_red": occl[0]["waist_red"], "waist_skin": occl[0]["waist_skin"]}]
            rows = keep
            invalid = invalid + excluded

    red = float(np.median([r["waist_red"] for r in rows]))'''
assert old in s
s = s.replace(old, new, 1)
old2 = '''    per_frame = sorted(rows + [r for r in []], key=lambda r: r["frame"])'''
new2 = '''    per_frame = sorted(rows, key=lambda r: r["frame"])'''
assert old2 in s
s = s.replace(old2, new2, 1)
old3 = '''            "invalid_frames": invalid, "per_frame": per_frame, "tier": tier,'''
new3 = '''            "invalid_frames": invalid, "excluded_occlusion": excluded,
            "per_frame": per_frame, "tier": tier,'''
assert old3 in s
s = s.replace(old3, new3, 1)
p.write_text(s, encoding="utf-8")
print("patched")
