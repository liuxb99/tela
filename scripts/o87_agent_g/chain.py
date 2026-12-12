#!/usr/bin/env python3
"""Agent G — chain: wait for lock_holder acquisition -> run determinism test -> release."""
import json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
READY = os.path.join(HERE, "holder_ready.json")
DONE = os.path.join(HERE, "CHAIN_DONE.json")
PY = sys.executable

def log(msg):
    with open(os.path.join(HERE, "chain.log"), "a", encoding="utf-8") as f:
        f.write("[%s] %s\n" % (time.strftime("%H:%M:%S"), msg))
    print(msg, flush=True)

# 1. wait for holder to acquire the GPU lock (F batch must finish first)
deadline = time.time() + 14400
while time.time() < deadline:
    if os.path.exists(READY):
        try:
            st = json.load(open(READY, encoding="utf-8"))
        except Exception:
            st = {}
        if st.get("acquired"):
            log("holder acquired (pid=%s) — starting determinism test" % st.get("pid"))
            break
        log("holder reported acquired=%s — aborting" % st.get("acquired"))
        json.dump({"phase": "holder-not-acquired", "state": st}, open(DONE, "w"))
        sys.exit(1)
    time.sleep(20)
else:
    log("TIMEOUT waiting for holder")
    json.dump({"phase": "timeout"}, open(DONE, "w"))
    sys.exit(2)

# 2. run determinism test (holder holds the lock; script writes determinism_results.json)
log("running determinism_test.py ...")
rc = subprocess.call([PY, os.path.join(HERE, "determinism_test.py")],
                     stdout=open(os.path.join(HERE, "determinism_chain.log"), "w"),
                     stderr=subprocess.STDOUT)
log("determinism_test.py rc=%d" % rc)

# 3. release the lock (holder watches for this file)
open(os.path.join(HERE, "holder_release"), "w").write("done\n")
time.sleep(5)

res = {}
try:
    res = json.load(open(os.path.join(HERE, "determinism_results.json"), encoding="utf-8"))
except Exception as e:
    res = {"error": str(e)}
json.dump({"phase": "complete", "det_rc": rc, "bit_exact": res.get("bit_exact")},
          open(DONE, "w", encoding="utf-8"))
log("chain complete: bit_exact=%s" % res.get("bit_exact"))