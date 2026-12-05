import json
for tag in ["w04","wA","wB","wC"]:
    d=json.load(open(f"r13/qc/r04_{tag}_metrics.json",encoding="utf-8"))
    for n,w in d["windows"].items():
        if w.get("status"): continue
        m=w["meta"]
        print(n, "det gen %.2f guide %.2f clip %.2f" % (m["gen"]["det"], m["guide"]["det"], m["clip"]["det"]),
              "guide_det_orig %.2f retry+%d" % (m["guide"]["det_orig"], m["guide"]["n_retry_recovered"]),
              "usable %d (%.3f)" % (w["measurable"]["n_usable_frames"], w["measurable"]["usable_frac"]),
              "cleaner %.3f" % w["measurable"]["cleaner_bad_frac"])
