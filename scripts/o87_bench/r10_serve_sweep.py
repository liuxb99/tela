#!/usr/bin/env python3
# R10 — serve-mode performance sweep toward <=45s (O87 / RTX 4060 8GB)
# Configs restart serve (startup flags are global). Each config: 3 jobs, same prompt/seed family.
# E0 baseline | E1 vae-video-dec=int8:bf16 | E2 vae-video-dec=int4 | E3 cuda-graph on
# E4 preload-codecs on | E5 combo (E1+E3+E4)
# Usage: python r10_serve_sweep.py [--configs E0,E1,...]
import json, os, subprocess, sys, time, hashlib, urllib.request, urllib.error

TELA = r"D:\AI-Work\tela-wt-upm\native\build\sm89\tela.exe"
FFPROBE = r"D:\AI-Work\tela-wt-int\native\build\sm89\ffprobe.exe"
FFMPEG = r"D:\AI-Work\tela-wt-int\native\build\sm89\ffmpeg.exe"
MODELS = r"D:\AI-Work\tela\models"
SPILL = r"D:\AI-Work\tela\spill"
WORKDIR = r"D:\AI-Work\o87-dw\serve_work"
OUTDIR = r"D:\AI-Work\o87-dw\bench\r10_sweep"
REF = r"D:\AI-Work\o87-dw\mv_nangong\ref_nangong_672x384.png"
PORT = 8765
BASE = f"http://127.0.0.1:{PORT}"
PROMPT = ("cinematic wide establishing shot, a beautiful Chinese xianxia dancer with long "
          "black hair and golden ornaments performs a graceful spin on a moonlit celestial "
          "stone platform, layered orange-gold silk costume with translucent sleeves, plum "
          "petals swirling, massive full moon backdrop, volumetric rim light")

CONFIGS = {
    "E0": [],
    "E1": ["--quant", "vae-video-dec=int8:bf16"],
    "E2": ["--quant", "vae-video-dec=int4"],
    "E3": ["--cuda-graph", "on"],
    "E4": ["--preload-codecs", "on"],
    "E5": ["--quant", "vae-video-dec=int8:bf16", "--cuda-graph", "on", "--preload-codecs", "on"],
}
os.makedirs(OUTDIR, exist_ok=True)
os.makedirs(WORKDIR, exist_ok=True)

def log(msg): print(f"[r10 {time.strftime('%H:%M:%S')}] {msg}", flush=True)

def http(method, path, body=None, timeout=30, raw=False):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, method=method)
    if data: req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            payload = r.read()
            return r.status, (payload if raw else json.loads(payload))
    except urllib.error.HTTPError as e:
        payload = e.read()
        try: return e.code, json.loads(payload)
        except Exception: return e.code, {"raw": payload[:400].decode(errors="replace")}

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""): h.update(chunk)
    return h.hexdigest()

def vram_mb():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.strip()
        return int(out.splitlines()[0])
    except Exception:
        return -1

def probe(path):
    r = subprocess.run([FFPROBE, "-v", "error", "-select_streams", "v:0",
                        "-show_entries", "stream=width,height,nb_frames", "-of", "json", path],
                       capture_output=True, text=True, timeout=30)
    try:
        st = json.loads(r.stdout)["streams"][0]
        return {"w": st["width"], "h": st["height"], "frames": int(st.get("nb_frames", 0))}
    except Exception:
        return {"w": 0, "h": 0, "frames": 0}

def start_serve(cfg, logpath):
    env = dict(os.environ); env["TELA_MODELS"] = MODELS
    cmd = [TELA, "serve", "--preset", "anyflow2-ref2va",
           "--quant", "dit=int8", "--quant", "text=int8", "--audio", "generate",
           "--vram-budget", "auto", "--spill-dir", SPILL,
           "--listen", f"127.0.0.1:{PORT}", "--work-dir", WORKDIR,
           "--allow-local-paths", "--log-format", "json"] + cfg
    log(f"serve[{cfg_name}] starting: {' '.join(cmd[3:])}")
    fh = open(logpath, "wb")
    return subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env), fh

def wait_ready(timeout_s=480):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            code, _ = http("GET", "/readyz", timeout=5)
            if code == 200: return True, time.time() - t0
        except Exception: pass
        time.sleep(3)
    return False, time.time() - t0

def run_job(seed, tag):
    body = {"prompt": PROMPT, "frames": 124, "seed": seed,
            "options": ["size=672x384", "upscaler=relayvsr"],
            "refs": [REF + ":672x384"]}
    t0 = time.time()
    code, j = http("POST", "/v1/videos", body, timeout=60)
    if code not in (200, 201, 202):
        return {"tag": tag, "ok": False, "error": f"POST {code}: {str(j)[:200]}"}
    job_id = j.get("id"); peak = 0
    while True:
        time.sleep(2)
        code, st = http("GET", f"/v1/videos/{job_id}", timeout=30)
        peak = max(peak, vram_mb())
        status = st.get("status")
        if status == "completed":
            wall = time.time() - t0
            mp4 = os.path.join(OUTDIR, f"{tag}.mp4")
            with urllib.request.urlopen(urllib.request.Request(
                    BASE + f"/v1/videos/{job_id}/content"), timeout=300) as r:
                open(mp4, "wb").write(r.read())
            info = probe(mp4)
            bd = st.get("tela") or {}
            res = {"tag": tag, "ok": True, "wall_s": round(wall, 1), "vram_peak_mb": peak,
                   "sha256": sha256(mp4)[:16], **info,
                   "wall_ms": bd.get("wall_ms"), "dit_ms": bd.get("dit_ms"),
                   "encode_ms": bd.get("encode_ms"), "decode_ms": bd.get("decode_ms"),
                   "io_ms": bd.get("io_ms")}
            log(f"{tag} done wall={res['wall_s']}s dit={bd.get('dit_ms')} dec={bd.get('decode_ms')} vram={peak}MiB")
            return res
        if status == "failed":
            return {"tag": tag, "ok": False, "job_id": job_id,
                    "error": str(st.get("error"))[:300], "wall_s": round(time.time() - t0, 1)}
        if time.time() - t0 > 900:
            return {"tag": tag, "ok": False, "error": "poll timeout", "status": status}

def run_config(name, cfg):
    global cfg_name
    cfg_name = name
    results = {"config": name, "flags": cfg, "jobs": []}
    logpath = os.path.join(OUTDIR, f"serve_{name}.log")
    proc, fh = start_serve(cfg, logpath)
    try:
        ready, ready_s = wait_ready()
        results["ready_s"] = round(ready_s, 1)
        if not ready:
            results["error"] = "not ready"; return results
        for i, seed in enumerate((42, 43, 44), 1):
            res = run_job(seed, f"{name}_s{i:02d}")
            results["jobs"].append(res)
            if not res["ok"]: break
        walls = [j["wall_s"] for j in results["jobs"] if j["ok"]]
        results["wall_median_s"] = sorted(walls)[len(walls) // 2] if len(walls) >= 2 else (walls[0] if walls else None)
        results["wall_min_s"] = min(walls) if walls else None
        results["vram_peak_max_mb"] = max((j.get("vram_peak_mb", 0) for j in results["jobs"]), default=0)
        # quality strip at t=2s for first successful job
        ok_jobs = [j for j in results["jobs"] if j["ok"]]
        if ok_jobs:
            mp4 = os.path.join(OUTDIR, f"{name}_s01.mp4")
            png = os.path.join(OUTDIR, f"{name}_t2.png")
            subprocess.run([FFMPEG, "-y", "-v", "error", "-ss", "2.0", "-i", mp4,
                            "-frames:v", "1", png], capture_output=True, timeout=60)
            results["quality_png"] = png if os.path.exists(png) else None
        return results
    finally:
        proc.terminate()
        try: proc.wait(timeout=30)
        except Exception: proc.kill()
        fh.close()
        time.sleep(5)  # let VRAM settle

def main():
    names = list(CONFIGS)
    if "--configs" in sys.argv:
        names = [n.strip() for n in sys.argv[sys.argv.index("--configs") + 1].split(",")]
    all_res = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "configs": []}
    out_json = os.path.join(OUTDIR, "r10_results.json")
    for n in names:
        r = run_config(n, CONFIGS[n])
        all_res["configs"].append(r)
        json.dump(all_res, open(out_json, "w"), indent=2, ensure_ascii=False)  # incremental
        log(f"config {n}: median={r.get('wall_median_s')}s min={r.get('wall_min_s')}s")
    # summary
    summ = {}
    for r in all_res["configs"]:
        summ[r["config"]] = {"median_s": r.get("wall_median_s"), "min_s": r.get("wall_min_s"),
                             "vram_mb": r.get("vram_peak_max_mb")}
    all_res["summary"] = summ
    json.dump(all_res, open(out_json, "w"), indent=2, ensure_ascii=False)
    log("SUMMARY: " + json.dumps(summ))

cfg_name = "?"
if __name__ == "__main__":
    main()