#!/usr/bin/env python3
"""Agent G — live lock holder: waits for GPU quiet (F's batch end), then HOLDS the lock.

Stays alive so the lock owner-pid never goes stale (the CLI `lock` action exits,
which made F break the lock as stale). Writes holder_ready.json when acquired.
"""
import json, os, sys, time

sys.path.insert(0, r"D:\AI-Work\tela-wt-e\scripts\o87_batch")
from gpu_mutex import GpuMutex  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
READY = os.path.join(HERE, "holder_ready.json")
LOG = os.path.join(HERE, "holder.log")

def log(msg):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write("[%s] %s\n" % (time.strftime("%H:%M:%S"), msg))
    print(msg, flush=True)

m = GpuMutex(r"D:\AI-Work\tela\.gpu.lock",
             ["http://127.0.0.1:8080/health"],
             busy_util_pct=20, busy_vram_mb=1500,
             poll_s=15.0, stale_lock_s=7200,
             label="o87-agent-g-determinism",
             use_named_mutex=False)

log("waiting for GPU quiet + lock (F batch must finish) ...")
ok = m.acquire(timeout_s=14400)  # up to 4h
with open(READY, "w", encoding="utf-8") as f:
    json.dump({"acquired": ok, "pid": os.getpid(), "ts": time.time(),
               "label": "o87-agent-g-determinism"}, f)
log("acquired=%s pid=%d — holding for up to 6h" % (ok, os.getpid()))

# hold until killed (release happens externally via gpu_mutex.py unlock or process kill)
deadline = time.time() + 21600
while time.time() < deadline:
    time.sleep(30)
    if not os.path.exists(os.path.join(HERE, "holder_release")):
        continue
    break
try:
    m.release()
    log("released")
except Exception as e:
    log("release error: %s" % e)