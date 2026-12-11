#!/usr/bin/env python3
"""Agent G — Strata/mutex verification:
  A) Strata probe against the live mock Strata server (:8080)
  B) strata_busy gating: fake busy health -> acquire blocks; idle -> acquire succeeds
  C) lock-file exclusivity: held lock blocks a second acquirer; release unblocks
  D) stale-lock breaking: dead-pid lock is broken automatically
  E) nvidia-smi gating: VRAM>=busy_vram_mb -> gpu_busy (observed live during render)
"""
import json, os, subprocess, sys, threading, time, urllib.request, http.server, socketserver

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, "D:/AI-Work/tela-wt-e/scripts/o87_batch")
import gpu_mutex as gm

OUT = []
def rec(name, ok, detail):
    OUT.append({"check": name, "pass": ok, "detail": detail})
    print("[%s] %s — %s" % ("PASS" if ok else "FAIL", name, detail), flush=True)

# --- fake strata health server with switchable busy state ---
class H(http.server.BaseHTTPRequestHandler):
    busy = False
    def do_GET(self):
        body = json.dumps({"status": "ok", "service": "strata", "busy": H.busy,
                           "queue": {"pending": 1 if H.busy else 0, "running": 0}}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body))); self.end_headers()
        self.wfile.write(body)
    def log_message(self, *a): pass

def main():
    srv = socketserver.TCPServer(("127.0.0.1", 18099), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    # A) real mock Strata on :8080 (started separately) — probe liveness
    try:
        with urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=4) as r:
            body = json.loads(r.read())
        rec("A strata-live-probe", r.status == 200,
            "status=200 body_keys=%s busy_field_present=%s" % (sorted(body.keys()), "busy" in body))
    except Exception as e:
        rec("A strata-live-probe", False, "no live Strata on :8080 (%s)" % str(e)[:120])

    # B) strata_busy gating with fake busy server
    # (busy_vram_mb=100000 disables nvidia-smi interference: tela serve is resident)
    m_busy = gm.GpuMutex(lock_file=os.path.join(HERE, "t_lock_b.lock"),
                         strata_urls=["http://127.0.0.1:18099/health"], poll_s=1.0,
                         busy_vram_mb=100000, busy_util_pct=100)
    H.busy = True
    st = m_busy.probe()
    rec("B1 strata-busy-detected", st["strata_busy"] is True,
        "probe with busy=true health -> strata_busy=%s" % st["strata_busy"])
    t0 = time.time()
    ok = m_busy.acquire(timeout_s=4)
    rec("B2 acquire-blocked-while-busy", ok is False,
        "acquire(timeout=4s) while Strata busy returned %s after %.1fs" % (ok, time.time() - t0))
    H.busy = False
    t0 = time.time()
    ok = m_busy.acquire(timeout_s=8)
    rec("B3 acquire-succeeds-when-idle", ok is True,
        "acquire after busy->idle returned %s after %.1fs" % (ok, time.time() - t0))
    m_busy.release()

    # C) lock-file exclusivity (holder = separate live pid via subprocess sleep)
    lockpath = os.path.join(HERE, "t_lock_c.lock")
    holderpid_file = os.path.join(HERE, "t_lock_c.holder_pid")
    for f in (lockpath, holderpid_file):
        try: os.unlink(f)
        except OSError: pass
    holder = subprocess.Popen([sys.executable, "-c",
        "import time,os,json,sys;"
        "open(sys.argv[1],'w').write(str(os.getpid()));"
        "fd=os.open(sys.argv[2],os.O_CREAT|os.O_EXCL|os.O_WRONLY);"
        "os.write(fd,json.dumps({'pid':os.getpid(),'host':'x','user':'y','label':'holder','shot':'','ts':time.time()}).encode());"
        "os.close(fd);time.sleep(20)", holderpid_file, lockpath])
    time.sleep(2)
    m2 = gm.GpuMutex(lock_file=lockpath, strata_urls=[], poll_s=1.0,
                     busy_vram_mb=100000, busy_util_pct=100)
    t0 = time.time()
    ok = m2.acquire(timeout_s=4)
    rec("C1 lock-blocks-second-acquirer", ok is False,
        "second acquire while holder pid alive returned %s after %.1fs" % (ok, time.time() - t0))
    st = m2.probe()
    real_holder_pid = int(open(holderpid_file).read())
    rec("C2 lock-owner-visible",
        st["lock"].get("held") and st["lock"].get("owner", {}).get("pid") == real_holder_pid,
        "probe lock owner pid=%s vs holder's actual os.getpid()=%s (Popen.pid=%s differs: venv launcher wrapper)"
        % (st["lock"].get("owner", {}).get("pid"), real_holder_pid, holder.pid))
    holder.wait()  # holder exits -> pid dead -> stale
    time.sleep(1)
    ok = m2.acquire(timeout_s=6)
    rec("C3 dead-pid-lock-broken", ok is True,
        "acquire after holder exit (dead pid) returned %s — stale broken" % ok)
    m2.release()
    try: os.unlink(lockpath)
    except OSError: pass

    # D) stale-lock by age: lock file with old ts and live pid
    lockpath2 = os.path.join(HERE, "t_lock_d.lock")
    with open(lockpath2, "w") as f:
        json.dump({"pid": os.getpid(), "host": "x", "user": "y", "label": "old", "shot": "",
                   "ts": time.time() - 100000}, f)
    m3 = gm.GpuMutex(lock_file=lockpath2, strata_urls=[], poll_s=1.0, stale_lock_s=3600,
                     busy_vram_mb=100000, busy_util_pct=100)
    t0 = time.time()
    ok = m3.acquire(timeout_s=6)
    rec("D stale-by-age-broken", ok is True,
        "lock age>stale_lock_s broken, acquire=%s after %.1fs" % (ok, time.time() - t0))
    m3.release()
    try: os.unlink(lockpath2)
    except OSError: pass

    # E) nvidia-smi gating (current state; if tela serve resident -> gpu_busy True)
    m4 = gm.GpuMutex(strata_urls=[])
    st = m4.probe()
    gpu = st["gpu"]
    expected = (gpu["util_gpu_pct"] >= 20 or gpu["vram_used_mb"] >= 1500) if gpu else None
    rec("E nvidia-smi-gating", st["gpu_busy"] == expected,
        "gpu=%s gpu_busy=%s (expected %s from thresholds)" % (gpu, st["gpu_busy"], expected))

    srv.shutdown()
    p = os.path.join(HERE, "mutex_verification.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(OUT, f, indent=1, ensure_ascii=False)
    print("saved", p)
    npass = sum(1 for r in OUT if r["pass"])
    print("RESULT %d/%d PASS" % (npass, len(OUT)))
    return 0 if npass == len(OUT) else 1

if __name__ == "__main__":
    sys.exit(main())
