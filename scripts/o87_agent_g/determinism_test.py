#!/usr/bin/env python3
"""Agent G — determinism retest: fixed --vram-budget + exclusive GPU, same seed twice."""
import json, os, subprocess, sys, time, hashlib

HERE = os.path.dirname(os.path.abspath(__file__))
TELA = "D:/AI-Work/tela-wt-b/native/build/sm89/tela.exe"
PROMPT = "A red fox trots through a forest clearing, golden morning light"
COMMON = [TELA, "render",
          "--preset", "anyflow2-ref2va",
          "--quant", "dit=int8", "--quant", "text=int8",
          "--spark", "on",
          "--size", "480x256", "--frames", "33",
          "--seed", "42124",
          "--audio", "generate",
          "--vram-budget", "5gb",
          "--prompt", PROMPT]
ENV = dict(os.environ, TELA_MODELS="D:/AI-Work/tela/models",
           TELA_SPILL_DIR="D:/AI-Work/tela/spill")

def framemd5(mp4):
    out = subprocess.run(["ffmpeg", "-i", mp4, "-map", "0:v", "-f", "framemd5", "-"],
                         capture_output=True, text=True, timeout=120)
    hashes = []
    for line in out.stdout.splitlines():
        if line.startswith("Frame ") or (len(line) > 60 and line[36:44] == "0,0,0,0"):
            pass
        parts = line.split(",")
        if len(parts) >= 6 and parts[0].strip().isdigit() or (len(parts) >= 5 and "Frame" in line):
            pass
    # robust: framemd5 data lines look like:
    # 0,          0,          0,        1,   184320, 2fc7149da1a78474656856be828a10d5
    # (stream#, dts, pts, duration, size, hash) = 6 fields; header lines start with '#'
    import re
    hex32 = re.compile(r"^[0-9a-f]{32}$")
    for line in out.stdout.splitlines():
        if line.strip().startswith("#") or not line.strip():
            continue
        fields = line.split(",")
        if len(fields) >= 6 and hex32.match(fields[-1].strip()):
            hashes.append(fields[-1].strip())
    return hashes

def run_once(tag):
    out = os.path.join(HERE, "det_%s.mp4" % tag)
    log = os.path.join(HERE, "det_%s.log" % tag)
    t0 = time.time()
    with open(log, "w") as fh:
        rc = subprocess.call(COMMON + ["-o", out], stdout=fh, stderr=subprocess.STDOUT, env=ENV)
    dt = time.time() - t0
    return rc, out, log, dt

def main():
    results = {"test": "determinism-vram5gb-exclusive", "binary": TELA,
               "cmd": " ".join(COMMON), "env": {"TELA_MODELS": ENV["TELA_MODELS"], "TELA_SPILL_DIR": ENV["TELA_SPILL_DIR"]}}
    runs = []
    for tag in ("run1", "run2"):
        rc, out, log, dt = run_once(tag)
        h = framemd5(out) if rc == 0 and os.path.exists(out) else []
        runs.append({"tag": tag, "rc": rc, "e2e_s": round(dt, 1), "frames_hashed": len(h),
                     "overall_md5": hashlib.md5("".join(h).encode()).hexdigest() if h else None,
                     "per_frame_first3": h[:3]})
        print("%s: rc=%d e2e=%.1fs frames=%d overall=%s" % (tag, rc, dt, len(h), runs[-1]["overall_md5"]), flush=True)
        if rc != 0:
            tail = open(log, errors="replace").read()[-800:]
            runs[-1]["log_tail"] = tail
    results["runs"] = runs
    if len(runs) == 2 and all(r["rc"] == 0 for r in runs) and runs[0]["overall_md5"]:
        bitexact = runs[0]["overall_md5"] == runs[1]["overall_md5"]
        results["bit_exact"] = bitexact
        if not bitexact:
            # PSNR between the two renders
            ps = subprocess.run(["ffmpeg", "-i", os.path.join(HERE, "det_run1.mp4"),
                                 "-i", os.path.join(HERE, "det_run2.mp4"),
                                 "-lavfi", "psnr", "-f", "null", "-"],
                                capture_output=True, text=True, timeout=300)
            results["psnr_raw"] = [l for l in ps.stderr.splitlines() if "PSNR" in l][-3:]
            results["psnr_summary"] = ps.stderr.splitlines()[-1] if ps.stderr else ""
    p = os.path.join(HERE, "determinism_results.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1, ensure_ascii=False)
    print("saved", p)
    print(json.dumps({k: results[k] for k in ("bit_exact",) if k in results}, indent=1))
    return 0

if __name__ == "__main__":
    sys.exit(main())
