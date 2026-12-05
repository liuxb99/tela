# -*- coding: utf-8 -*-
import json, pathlib
p = pathlib.Path(r"D:\AI-Design\tela-native\rd\r13\qc\motion_qc.json")
d = json.loads(p.read_text(encoding="utf-8"))
print("CROSS floor mean:", d["controls"]["cross_shot_floor_mean"])
print()
for k, v in d["controls"]["cross_shot_floor"].items():
    print(" ", k, v)
print()
for r in d["shots"]:
    if not r["measurable"]:
        print(r["shot"], "UNMEAS", r["pixel_only"]); continue
    n = r["null"]; ps = r["pose"]
    print("shot%02d det=%.2f/%.2f ang=%+.3f pos=%+.3f mirror=%+.3f/%+.3f" % (
        r["shot"], r["pose_detect_rate"]["source"], r["pose_detect_rate"]["generated"],
        ps["pearson_angle_mean"], ps["pearson_pos_mean"], ps["mirror_angle"], ps["mirror_pos"]))
    print("   jd real", n["joint_distance_real"], "null", n["joint_distance_null"])
    print("   iou real", n["iou_real"], "null", n["iou_null"])
    print("   ang null", n["angle_null"])
    print("   reversed", n["reversed"])
    print("   rhythm guide", r["rhythm"]["vs_guide_wav"])
    print("   rhythm src  ", r["rhythm"]["vs_source_audio"])
    print("   energy", r["energy"])
