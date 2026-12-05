"""Ceiling ratio: compute the floor on ALL frames, not usable-only.

On w301 the usable-frame floor has n=2 (clip visibility 0.38 x guide 0.44 leaves almost no
joint overlap), which makes the ratio meaningless. The all-frames floor has n=14. The ratio
itself is still computed on the render's usable-frame rigid error, i.e. "how much worse than
its own condition is the render", with n>=10 required on the floor.
"""
import pathlib

p = pathlib.Path(r"D:\AI-Design\tela-native\rd\r13\qc\r04_w04_qc.py")
s = p.read_text(encoding="utf-8")

old = '''    floor_n = ((pcv or {}).get("joint_err_torso_units_rigid") or {}).get("n")
    if pcu is not None and v["clip_vs_guide_floor_median"] and floor_n and floor_n >= 20:
        ratio = pcu["joint_err_torso_units_rigid"]["median"] / v["clip_vs_guide_floor_median"]
        v["gen_vs_clip_over_ceiling_ratio"] = round(float(ratio), 3)
        v["pose_gen_vs_clip_vs_ceiling"] = "PASS" if ratio <= th["ceiling_ratio_max"] else "FAIL"'''

new = '''    pca = out.get("pose_clip_vs_guide") or pcv
    floor_all = ((pca or {}).get("joint_err_torso_units_rigid") or {})
    floor_n = floor_all.get("n")
    if pcu is not None and floor_all.get("median") and floor_n and floor_n >= 10:
        ratio = pcu["joint_err_torso_units_rigid"]["median"] / floor_all["median"]
        v["gen_vs_clip_over_ceiling_ratio"] = round(float(ratio), 3)
        v["clip_floor_all_frames_rigid"] = floor_all["median"]
        v["clip_floor_all_frames_n"] = floor_n
        v["pose_gen_vs_clip_vs_ceiling"] = "PASS" if ratio <= th["ceiling_ratio_max"] else "FAIL"'''
assert old in s
s = s.replace(old, new)

# report: say which floor the ratio uses
s = s.replace("`gen/clip-floor ratio` = gen-vs-clip rigid median / clip-vs-guide rigid median on the \"\n             \"same usable frames",
              "`gen/clip-floor ratio` = gen-vs-clip rigid median (usable frames) / clip-vs-guide rigid \"\n             \"median (all frames")
p.write_text(s, encoding="utf-8")
import ast
ast.parse(s)
print("patched ok")
