import json, statistics
d=json.load(open("r13/qc/r04_identity_nine.json",encoding="utf-8"))
pairs=d["pairs"]
ex=[p for p in pairs if "w303" not in (p["a"],p["b"])]
print("ex-w303 n",len(ex),"hist min %.4f mean %.4f"%(min(p["hist"] for p in ex), statistics.mean(p["hist"] for p in ex)),
      "face min %.4f mean %.4f"%(min(p["face"] for p in ex), statistics.mean(p["face"] for p in ex)))
w303=[p for p in pairs if "w303" in (p["a"],p["b"])]
print("w303 pairs n",len(w303),"hist min %.4f max %.4f face min %.4f max %.4f"%(min(p["hist"] for p in w303),max(p["hist"] for p in w303),min(p["face"] for p in w303),max(p["face"] for p in w303)))
