#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""r11_run.py — R11 long-batch acceptance driver.

Phase A: 10 consecutive shots (production chained mode).
Phase B: 40-shot stress (text-only; cycles 1+2 determinism pairs).
Waits for GPU idle, runs o87_batch.py per phase, then computes
cold/hot median/P95/VRAM/failure-rate/SHA256 stats -> r11_results.json.

Usage: py r11_run.py [--phase a|b|both]
"""
import argparse, json, os, statistics, subprocess, sys, time

O87D = r"D:\AI-Work\o87-dw"
BENCH = os.path.join(O87D, "bench", "r11")
BATCH_PY = r"D:\AI-Work\tela-wt-int\scripts\o87_batch\o87_batch.py"
SPECS = {"a": os.path.join(O87D, "inbox", "o87-tela-r11-10shot.json"),
         "b": os.path.join(O87D, "inbox", "o87-tela-r11-40shot.json")}

def log(msg):
    print("[r11 %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)

def gpu_idle(util_max=20, vram_max=1500):
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15).stdout.strip()
        util, vram = [int(x) for x in out.split(",")]
        return util <= util_max and vram <= vram_max
    except Exception:
        return False

def wait_gpu(timeout_s=7200):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if gpu_idle():
            return True
        time.sleep(30)
    return False

def run_phase(phase):
    out_dir = os.path.join(BENCH, "phase_" + phase.upper())
    os.makedirs(out_dir, exist_ok=True)
    cmd = [sys.executable, BATCH_PY, "--shots", SPECS[phase],
           "--out-dir", out_dir, "--keep-going"]
    env = dict(os.environ); env["TELA_MODELS"] = r"D:\AI-Work\tela\models"
    log("phase %s: %s" % (phase, " ".join(cmd)))
    t0 = time.time()
    rc = subprocess.call(cmd, env=env)
    log("phase %s finished rc=%d wall=%.1fs" % (phase, rc, time.time() - t0))
    return out_dir, rc

def collect(phase, out_dir, batch_rc):
    state_p = os.path.join(out_dir, "state.json")
    metrics_p = os.path.join(out_dir, "metrics.jsonl")
    state = json.load(open(state_p, encoding="utf-8")) if os.path.exists(state_p) else {}
    metrics = []
    if os.path.exists(metrics_p):
        for line in open(metrics_p, encoding="utf-8"):
            line = line.strip()
            if line:
                metrics.append(json.loads(line))
    shots = state.get("shots", state) if isinstance(state, dict) else {}
    rows = []
    if isinstance(shots, dict):
        for sid, st in shots.items():
            if isinstance(st, dict):
                rows.append({"id": sid, "status": st.get("status"),
                             "e2e_s": st.get("e2e_s"), "vram_peak_mb": st.get("vram_peak_mb"),
                             "out_sha256": st.get("out_sha256")})
    ok = [r for r in rows if r["status"] == "done" and r.get("e2e_s")]
    walls = sorted(r["e2e_s"] for r in ok)
    p95 = walls[max(0, int(round(0.95 * len(walls))) - 1)] if walls else None
    res = {
        "phase": phase, "batch_rc": batch_rc,
        "n_shots": len(rows), "n_ok": len(ok),
        "failure_rate": round((len(rows) - len(ok)) / len(rows), 4) if rows else None,
        "cold_first_s": walls[0] if walls else None,
        "hot_median_s": statistics.median(walls[1:]) if len(walls) > 1 else None,
        "p95_s": p95, "min_s": walls[0] if walls else None, "max_s": walls[-1] if walls else None,
        "vram_peak_max_mb": max((r["vram_peak_mb"] or 0) for r in rows) if rows else None,
        "shots": rows, "n_metrics_attempts": len(metrics),
    }
    return res

def determinism_check(res_b):
    """Phase B: cycles 1+2 share (prompt,seed) with ref=none -> out_sha256 must match."""
    by_id = {r["id"]: r for r in res_b["shots"]}
    pairs, matched = [], 0
    for i in range(1, 11):
        a, b = by_id.get("c1_s%02d" % i), by_id.get("c2_s%02d" % i)
        if a and b and a.get("out_sha256") and b.get("out_sha256"):
            same = a["out_sha256"] == b["out_sha256"]
            matched += int(same)
            pairs.append({"i": i, "c1": a["out_sha256"][:16], "c2": b["out_sha256"][:16], "match": same})
    return {"n_pairs": len(pairs), "n_match": matched,
            "bit_exact": len(pairs) > 0 and matched == len(pairs), "pairs": pairs}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="both", choices=["a", "b", "both"])
    args = ap.parse_args()
    os.makedirs(BENCH, exist_ok=True)
    results_path = os.path.join(BENCH, "r11_results.json")
    results = json.load(open(results_path, encoding="utf-8")) if os.path.exists(results_path) else {}

    phases = ["a", "b"] if args.phase == "both" else [args.phase]
    for phase in phases:
        if not wait_gpu():
            log("GPU not idle within timeout; aborting")
            break
        out_dir, rc = run_phase(phase)
        results[phase] = collect(phase, out_dir, rc)
        log("phase %s: ok=%d/%d hot_median=%s p95=%s vram_max=%s" % (
            phase, results[phase]["n_ok"], results[phase]["n_shots"],
            results[phase]["hot_median_s"], results[phase]["p95_s"],
            results[phase]["vram_peak_max_mb"]))
        json.dump(results, open(results_path, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
    if "b" in results:
        results["determinism"] = determinism_check(results["b"])
        log("determinism c1 vs c2: %s (%d/%d)" % (
            results["determinism"]["bit_exact"],
            results["determinism"]["n_match"], results["determinism"]["n_pairs"]))
        json.dump(results, open(results_path, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
    log("DONE -> %s" % results_path)

if __name__ == "__main__":
    main()