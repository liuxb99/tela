import json
d=json.load(open("r13/qc/r04_wA_metrics.json",encoding="utf-8"))
w=d["windows"]["w301"]
print(list(w["meta"].keys()))
print({k:v for k,v in w["meta"].items() if k!="files"})
print("measurable",w["measurable"])
print("audio",{k:v for k,v in w["audio"].items() if k not in ("rms",)})
