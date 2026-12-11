#!/usr/bin/env python3
"""Sample nvidia-smi VRAM/util every 0.5s + process RAM via psutil; write CSV."""
import subprocess, sys, time, csv, os

out_path = sys.argv[1]
duration = float(sys.argv[2]) if len(sys.argv) > 2 else 0  # 0 = until killed

try:
    import psutil
    HAVE_PSUTIL = True
except ImportError:
    psutil = None
    HAVE_PSUTIL = False

f = open(out_path, "w", newline="")
w = csv.writer(f)
w.writerow(["t", "vram_mib", "gpu_util", "ram_used_mib", "ram_avail_mib"])
t0 = time.time()
while True:
    t = time.time() - t0
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10)
        line = r.stdout.strip().split("\n")[0]
        vram, util = [x.strip() for x in line.split(",")]
    except Exception:
        vram, util = "", ""
    ram_used = ram_avail = ""
    if HAVE_PSUTIL:
        vm = psutil.virtual_memory()
        ram_used = str((vm.total - vm.available) // (1024 * 1024))
        ram_avail = str(vm.available // (1024 * 1024))
    w.writerow([f"{t:.1f}", vram, util, ram_used, ram_avail])
    f.flush()
    if duration and t > duration:
        break
    time.sleep(0.5)
f.close()