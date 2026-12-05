import pathlib
p = pathlib.Path("r13/qc/probe_waist.py")
s = p.read_text(encoding="utf-8")
old_load = """        if f in wanted and f < c["F"]:
            st = waist_band_stats(fr, c["lms"][f])
            if st:
                st["frame"] = f
                rows.append(st)
        f += 1
    cap.release()
    if not rows:
        return {"video": str(path), "status": "no measurable frame",
                "frames": c["F"], "det": round(float(c["det"]), 3)}
"""
new_load = """        if f in wanted and f < c["F"]:
            st = waist_band_stats(fr, c["lms"][f])
            if st:
                ok, why = frame_valid(st)
                st["frame"] = f
                if ok:
                    rows.append(st)
                else:
                    st["invalid_reason"] = why
                    invalid.append(st)
        f += 1
    cap.release()
    if not rows:
        return {"video": str(path), "status": "no measurable frame",
                "frames": c["F"], "det": round(float(c["det"]), 3),
                "invalid_frames": invalid, "n_valid_frames": 0}
"""
assert old_load in s
s = s.replace(old_load, new_load)
old_rows = """    cap = cv2.VideoCapture(str(path))
    rows = []
"""
new_rows = """    cap = cv2.VideoCapture(str(path))
    rows, invalid = [], []
"""
assert old_rows in s
s = s.replace(old_rows, new_rows)
old_ret = """            "frames_measured": len(rows), "per_frame": rows,"""
new_ret = """            "frames_measured": len(rows), "n_valid_frames": len(rows),
            "invalid_frames": invalid, "per_frame": rows,"""
assert old_ret in s
s = s.replace(old_ret, new_ret)
old_tier = """    tier = "strict" if strict else ("soft (machine boundary; confirm by eye)" if soft else "breach")"""
new_tier = """    if strict:
        tier = "strict"
    elif soft:
        tier = "soft (machine boundary; confirm by eye)"
    elif len(rows) < 3:
        tier = f"inconclusive (only {len(rows)} valid frames)"
    else:
        tier = "breach\""""
assert old_tier in s
s = s.replace(old_tier, new_tier)
p.write_text(s, encoding="utf-8")
print("patched")
