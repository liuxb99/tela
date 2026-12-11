#!/usr/bin/env python3
"""Hold GPU mutex across a subprocess command (smoke render wrapper for agent F)."""
import os, subprocess, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "o87_batch"))
sys.path.insert(0, r"D:\AI-Work\tela-wt-int\scripts\o87_batch")
from gpu_mutex import GpuMutex

def main():
    cmd = sys.argv[1:]
    m = GpuMutex(lock_file=r"D:\AI-Work\tela\.gpu.lock",
                 strata_urls=["http://127.0.0.1:8080/health"],
                 label="o87-int-smoke")
    ok = m.acquire(timeout_s=3600)
    print("[wrapper] acquired=%s" % ok, flush=True)
    if not ok:
        return 2
    try:
        r = subprocess.run(cmd)
        print("[wrapper] cmd rc=%s" % r.returncode, flush=True)
        return r.returncode
    finally:
        m.release()
        print("[wrapper] released", flush=True)

if __name__ == "__main__":
    sys.exit(main())