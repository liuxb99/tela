import json
d=json.load(open("r13/qc/r04_wC_metrics.json",encoding="utf-8"))
for n,w in d["windows"].items():
    if n!="w501": continue
    c=w["costume"]
    print("tier",c["tier"],"n_valid",c["n_valid_frames"],"invalid",c["invalid_frames"])
    for r in c["per_frame"]:
        print(r)
