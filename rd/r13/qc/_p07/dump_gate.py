import json

for t in ["wA", "wB", "wC"]:
    d = json.load(open(f"r13/qc/r04_{t}_rhythm_gate.json", encoding="utf-8"))
    print("==", t, json.dumps(d["gate"], ensure_ascii=False)[:400])
    for k, w in d["windows"].items():
        cf = w["cut_free"]
        cr = w["cut_response"]
        print(f"{k} cuts={w['cuts']} nseg={w['n_segments']} longest={w['longest_segment_frames']} "
              f"full gc={w['full_window']['gen_vs_clip']} gg={w['full_window']['gen_vs_guide']} "
              f"uc={w['full_window']['guide_vs_clip']} | cf gc={cf['gen_vs_clip']} "
              f"gg={cf['gen_vs_guide']} uc={cf['guide_vs_clip']} | "
              f"cutresp n={cr['n']} r={cr['r']} sign={cr['sign_match']} "
              f"null_gc_z={(w.get('null') or {}).get('gen_vs_clip', {}).get('z')} "
              f"null_gg_z={(w.get('null') or {}).get('gen_vs_guide', {}).get('z')}")
