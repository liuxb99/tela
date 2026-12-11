#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""O87 Agent C low-VRAM sweep runner.

Runs one tela render with a background NVML/psutil sampler, parses the
[tela:perf] telemetry from the render log, and appends one JSON line to
results.jsonl. Usage:

  python sweep_runner.py --name <tag> --size 960x544 --frames 124 \
      [--setenv KEY=VAL]... -- <extra tela render args...>

Fixed baseline: preset anyflow2-ref2va, dit=int8, ref smoke_ref.png,
--audio generate, seed 42124, standard fox prompt (o87c_prompt.txt).
"""
import argparse, csv, json, os, re, subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
TELA = r"D:/AI-Work/tela-wt-c/native/build-o87c/tela.exe"
MODELS = r"D:/AI-Work/tela/models"
REF = r"C:/Users/cyliu99/AppData/Local/hermes/cache/scratch/smoke/smoke_ref.png"
PROMPT = r"D:/AI-Work/tela-wt-c/native/o87c_prompt.txt"
SEED = "42124"

import psutil
try:
    import pynvml
    HAVE_NVML = True
except ImportError:  # pragma: no cover
    pynvml = None
    HAVE_NVML = False


class Sampler(threading.Thread):
    def __init__(self, interval=0.5):
        super().__init__(daemon=True)
        self.interval = interval
        self.rows = []
        self.stop_evt = threading.Event()
        if HAVE_NVML:
            pynvml.nvmlInit()
            self.h = pynvml.nvmlDeviceGetHandleByIndex(0)

    def run(self):
        t0 = time.time()
        while not self.stop_evt.is_set():
            t = time.time() - t0
            vram = util = ptx = prx = ""
            if HAVE_NVML:
                try:
                    mi = pynvml.nvmlDeviceGetMemoryInfo(self.h)
                    vram = str(mi.used // (1024 * 1024))
                    u = pynvml.nvmlDeviceGetUtilizationRates(self.h)
                    util = str(u.gpu)
                    ptx = str(pynvml.nvmlDeviceGetPcieThroughput(
                        self.h, pynvml.NVML_PCIE_UTIL_TX_BYTES) // 1024)  # MiB/s
                    prx = str(pynvml.nvmlDeviceGetPcieThroughput(
                        self.h, pynvml.NVML_PCIE_UTIL_RX_BYTES) // 1024)
                except Exception:
                    pass
            vm = psutil.virtual_memory()
            self.rows.append((t, vram, util, ptx, prx,
                              str((vm.total - vm.available) // (1024 * 1024)),
                              str(vm.available // (1024 * 1024))))
            time.sleep(self.interval)

    def peak(self):
        def col(i, conv):
            vals = [conv(r[i]) for r in self.rows if r[i] != ""]
            return (max(vals) if vals else None)
        ints = lambda s: int(s)
        return {
            "vram_peak_mib": col(1, ints),
            "gpu_util_peak_pct": col(2, ints),
            "pcie_tx_peak_mibs": col(3, ints),
            "pcie_rx_peak_mibs": col(4, ints),
            "ram_used_peak_mib": col(5, ints),
            "ram_avail_min_mib": col(6, ints),
            "samples": len(self.rows),
        }


def parse_log(path):
    txt = open(path, encoding="utf-8", errors="replace").read()
    out = {}
    m = re.search(r"vram_plan=resident=(\d+)/(\d+).*?peak_mib=(\d+)", txt)
    if m:
        out["resident_blocks"] = f"{m.group(1)}/{m.group(2)}"
        out["engine_peak_mib"] = int(m.group(3))
    m = re.search(r"enc=([\d.]+)s dit=([\d.]+)s vae=([\d.]+)s total=([\d.]+)s", txt)
    if m:
        out["enc_s"], out["dit_s"], out["vae_s"], out["total_s"] = (float(x) for x in m.groups())
    m = re.search(r"stages prompt_ms=([\d.]+).*?sample_ms=([\d.]+).*?decode_ms=([\d.]+)", txt)
    if m:
        out["prompt_ms"], out["sample_ms"], out["decode_ms"] = (float(x) for x in m.groups())
    m = re.search(r"dit_load budget_mib=(\d+).*?resident=(\d+)/(\d+).*?heap_mapped_mib=([\d.]+)", txt)
    if m:
        out["dit_load_budget_mib"] = int(m.group(1))
        out["dit_load_resident"] = f"{m.group(2)}/{m.group(3)}"
        out["heap_mapped_mib"] = float(m.group(4))
    out["weight_spill_events"] = len(re.findall(r"event=weight_spill", txt))
    out["preload_degraded"] = bool(re.search(r"preload_codecs degraded", txt))
    out["text_evictions"] = None
    m = re.search(r"text_evictions=(\d+)", txt)
    if m:
        out["text_evictions"] = int(m.group(1))
    m = re.search(r"ready in ([\d.]+) s", txt)
    if m:
        out["startup_s"] = float(m.group(1))
    m = re.search(r"weights\s+\S+ \| ([\d.]+ GB streamed \(\d+/\d+\)|[\d.]+ GB)", txt)
    if m:
        out["weights_line"] = m.group(1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--size", default="960x544")
    ap.add_argument("--frames", default="124")
    ap.add_argument("--out", default=None)
    ap.add_argument("--setenv", action="append", default=[])
    ap.add_argument("--no-ref", action="store_true")
    ap.add_argument("--", dest="extra", nargs=argparse.REMAINDER, default=[])
    a = ap.parse_args()
    extra = [x for x in a.extra if x != "--"]

    env = dict(os.environ)
    env["TELA_MODELS"] = MODELS
    for kv in a.setenv:
        k, _, v = kv.partition("=")
        env[k] = v

    out_mp4 = a.out or os.path.join(HERE, "out", f"{a.name}.mp4")
    os.makedirs(os.path.dirname(out_mp4), exist_ok=True)
    log_path = os.path.join(HERE, "logs", f"{a.name}.log")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    cmd = [TELA, "render", "--preset", "anyflow2-ref2va",
           "--quant", "dit=int8", "--quant", "text=int8",
           "--size", a.size, "--frames", a.frames, "--seed", SEED,
           "--audio", "generate", "--prompt", "@" + PROMPT, "-o", out_mp4]
    if not a.no_ref:
        cmd += ["--ref", REF]
    cmd += extra

    print(f"[{a.name}] CMD: {' '.join(cmd)}", flush=True)
    samp = Sampler()
    samp.start()
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8") as lf:
        rc = subprocess.call(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
    wall = time.time() - t0
    samp.stop_evt.set()
    samp.join(timeout=3)

    pk = samp.peak()
    tel = parse_log(log_path)
    rec = {"name": a.name, "rc": rc, "wall_s": round(wall, 1),
           "size": a.size, "frames": a.frames, "extra": extra,
           "setenv": a.setenv, "out": out_mp4, **pk, **tel}
    # sanity: engine peak vs sampler peak
    if pk.get("vram_peak_mib") and tel.get("engine_peak_mib"):
        rec["sampler_vs_engine_peak_delta"] = pk["vram_peak_mib"] - tel["engine_peak_mib"]
    with open(os.path.join(HERE, "results.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[{a.name}] rc={rc} wall={wall:.1f}s "
          f"vram_peak={pk.get('vram_peak_mib')}MiB engine_peak={tel.get('engine_peak_mib')}MiB "
          f"resident={tel.get('resident_blocks')} ram_peak={pk.get('ram_used_peak_mib')}MiB "
          f"pcie_tx={pk.get('pcie_tx_peak_mibs')}MiB/s enc={tel.get('enc_s')}s dit={tel.get('dit_s')}s "
          f"vae={tel.get('vae_s')}s total={tel.get('total_s')}s spill={tel.get('weight_spill_events')}",
          flush=True)
    sys.exit(0 if rc == 0 else rc)


if __name__ == "__main__":
    main()