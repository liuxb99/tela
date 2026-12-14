#!/usr/bin/env python3
# R08 — tela serve persistent-server throughput test (O87 / RTX 4060 8GB)
# Phase A: 6 sequential two-stage /v1/videos jobs (hot, model resident) -> wall median
# Phase B: determinism — identical job twice -> sha256 compare
# Phase C: legacy /render sync route -> dit_ms/decode_ms/encode_ms/io_ms breakdown
# Phase D: VRAM sampling + /free reclaim check
# Usage: python r08_serve_test.py [--jobs 6]
import json, os, subprocess, sys, time, hashlib, urllib.request, urllib.error

TELA = r"D:\AI-Work\tela-wt-upm\native\build\sm89\tela.exe"
FFPROBE = r"D:\AI-Work\tela-wt-int\native\build\sm89\ffprobe.exe"
MODELS = r"D:\AI-Work\tela\models"
SPILL = r"D:\AI-Work\tela\spill"
WORKDIR = r"D:\AI-Work\o87-dw\serve_work"
OUTDIR = r"D:\AI-Work\o87-dw\bench\r08_serve"
SERVE_LOG = r"D:\AI-Work\o87-dw\r08_serve.log"
PORT = 8765
BASE = f"http://127.0.0.1:{PORT}"
REF = r"D:\AI-Work\o87-dw\mv_nangong\ref_nangong_672x384.png"

os.makedirs(OUTDIR, exist_ok=True)
os.makedirs(WORKDIR, exist_ok=True)

def log(msg):
    print(f"[r08 {time.strftime('%H:%M:%S')}] {msg}", flush=True)

def http(method, path, body=None, timeout=30, raw=False):
    url = BASE + path
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    if data: req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            payload = r.read()
            return r.status, (payload if raw else json.loads(payload))
    except urllib.error.HTTPError as e:
        payload = e.read()
        try: return e.code, json.loads(payload)
        except Exception: return e.code, {"raw": payload[:500].decode(errors="replace")}

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""): h.update(chunk)
    return h.hexdigest()

def vram_mb():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10).stdout.strip()
        return int(out.splitlines()[0])
    except Exception:
        return -1

def probe(path):
    r = subprocess.run([FFPROBE, "-v", "error", "-select_streams", "v:0",
                        "-show_entries", "stream=width,height,nb_frames",
                        "-show_entries", "format=duration", "-of", "json", path],
                       capture_output=True, text=True, timeout=30)
    try:
        j = json.loads(r.stdout)
        st = j["streams"][0]; fm = j["format"]
        return {"w": st["width"], "h": st["height"], "frames": int(st.get("nb_frames", 0)),
                "dur": float(fm["duration"]), "audio": True}
    except Exception:
        a = subprocess.run([FFPROBE, "-v", "error", "-select_streams", "a:0",
                            "-show_entries", "stream=codec_name", "-of", "csv=p=0", path],
                           capture_output=True, text=True, timeout=30)
        return {"w": 0, "h": 0, "frames": 0, "dur": 0, "audio": bool(a.stdout.strip())}

def start_serve():
    env = dict(os.environ)
    env["TELA_MODELS"] = MODELS
    cmd = [TELA, "serve",
           "--preset", "anyflow2-ref2va",
           "--quant", "dit=int8", "--quant", "text=int8",
           "--audio", "generate",
           "--vram-budget", "auto", "--spill-dir", SPILL,
           "--listen", f"127.0.0.1:{PORT}",
           "--work-dir", WORKDIR,
           "--allow-local-paths",
           "--allow-legacy-render",
           "--log-format", "json"]
    log("starting serve: " + " ".join(cmd))
    fh = open(SERVE_LOG, "wb")
    p = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)
    return p, fh

def wait_ready(timeout_s=480):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            code, j = http("GET", "/readyz", timeout=5)
            if code == 200:
                return True, time.time() - t0
        except Exception:
            pass
        time.sleep(3)
    return False, time.time() - t0

def video_job(prompt, seed, ref=None):
    body = {"prompt": prompt, "frames": 124, "seed": seed,
            "options": ["size=672x384", "upscaler=relayvsr"]}
    if ref: body["refs"] = [ref + ":672x384"]
    return body

def run_job(prompt, seed, ref=None, tag=""):
    body = video_job(prompt, seed, ref)
    t0 = time.time()
    code, j = http("POST", "/v1/videos", body, timeout=60)
    if code not in (200, 201, 202):
        return {"tag": tag, "ok": False, "error": f"POST {code}: {j}"}
    job_id = j.get("id")
    log(f"{tag} queued {job_id}")
    peak = 0
    while True:
        time.sleep(2)
        code, st = http("GET", f"/v1/videos/{job_id}", timeout=30)
        v = vram_mb(); peak = max(peak, v)
        status = st.get("status")
        if status == "completed":
            wall = time.time() - t0
            mp4 = os.path.join(OUTDIR, f"{tag}.mp4")
            code2, _ = http("GET", f"/v1/videos/{job_id}/content", timeout=300, raw=True)
            with urllib.request.urlopen(urllib.request.Request(
                    BASE + f"/v1/videos/{job_id}/content"), timeout=300) as r:
                open(mp4, "wb").write(r.read())
            info = probe(mp4)
            tela_bd = st.get("tela") or {}
            res = {"tag": tag, "ok": True, "job_id": job_id, "wall_s": round(wall, 1),
                   "vram_peak_mb": peak, "sha256": sha256(mp4)[:16], **info,
                   "elapsed_s_reported": st.get("elapsed_s"),
                   "wall_ms": tela_bd.get("wall_ms"), "dit_ms": tela_bd.get("dit_ms"),
                   "encode_ms": tela_bd.get("encode_ms"), "decode_ms": tela_bd.get("decode_ms")}
            log(f"{tag} completed wall={res['wall_s']}s vram={peak}MiB {info['w']}x{info['h']}f{info['frames']}")
            return res
        if status == "failed":
            return {"tag": tag, "ok": False, "job_id": job_id,
                    "error": str(st.get("error"))[:300], "wall_s": round(time.time() - t0, 1)}
        if time.time() - t0 > 900:
            return {"tag": tag, "ok": False, "error": "poll timeout 900s", "status": status}

def main():
    n_jobs = 6
    if "--jobs" in sys.argv: n_jobs = int(sys.argv[sys.argv.index("--jobs") + 1])
    results = {"phase": "A", "jobs": []}
    proc, fh = start_serve()
    try:
        ready, ready_s = wait_ready()
        results["ready_s"] = round(ready_s, 1)
        log(f"serve ready in {ready_s:.1f}s")
        if not ready:
            results["error"] = "not ready"
            json.dump(results, open(os.path.join(OUTDIR, "r08_results.json"), "w"), indent=2)
            return
        # Phase A: throughput, mixed prompts (5 T2V + 1 with ref)
        prompts = [
            ("a xianxia dancer in gold filigree and orange chiffon spinning on a celestial platform under a full moon, plum petals swirling, cinematic", 71001, REF),
            ("cinematic wide shot of a moonlit celestial stone platform, golden lanterns floating, a dancer begins a slow graceful spin, plum petals", 71002, None),
            ("medium shot, dancer pirouetting, sheer chiffon sleeves fanning out like petals, golden hairpins catching moonlight, cinematic", 71003, None),
            ("low-angle orbiting camera, dancer spinning faster, ribbons tracing glowing rings, sky lanterns rising, moonlight rim light", 71004, None),
            ("wide dynamic shot, dancer performs a high leap with rotation, golden ribbons arcing like light streaks, full moon backdrop", 71005, None),
            ("close-up of the dancer's face mid-spin, amber eyes serene, golden chain across bangs swaying, lantern glow on skin, shallow DOF", 71006, None),
        ]
        for i, (p, s, r) in enumerate(prompts[:n_jobs], 1):
            res = run_job(p, s, r, tag=f"hot{i:02d}")
            results["jobs"].append(res)
            if not res["ok"]:
                results["phase"] = "A-partial"
                break
        walls = [j["wall_s"] for j in results["jobs"] if j["ok"]]
        results["wall_median_s"] = sorted(walls)[len(walls) // 2] if walls else None
        results["wall_min_s"] = min(walls) if walls else None
        results["vram_peak_max_mb"] = max((j.get("vram_peak_mb", 0) for j in results["jobs"]), default=0)
        # Phase B: determinism — same job twice
        d1 = run_job(prompts[2][0], prompts[2][1], None, tag="det1")
        d2 = run_job(prompts[2][0], prompts[2][1], None, tag="det2")
        results["determinism"] = {"det1": d1.get("sha256"), "det2": d2.get("sha256"),
                                  "match": d1.get("sha256") == d2.get("sha256") and d1.get("ok") and d2.get("ok")}
        log(f"determinism: {results['determinism']}")
        # Phase C: legacy /render sync breakdown
        spec = {"prompt": prompts[3][0], "seed": 71004, "frames": 124,
                "options": ["size=672x384", "upscaler=relayvsr"],
                "out": os.path.join(WORKDIR, "legacy_breakdown.mp4")}
        t0 = time.time()
        code, j = http("POST", "/render", spec, timeout=900)
        results["legacy_render"] = {"code": code, "resp": {k: j.get(k) for k in
            ("ok", "wall_ms", "dit_ms", "encode_ms", "decode_ms", "io_ms", "cache_hit", "frames", "width", "height")} if isinstance(j, dict) else str(j)[:300],
            "client_wall_s": round(time.time() - t0, 1)}
        log(f"legacy /render: {results['legacy_render']}")
        # Phase D: /free reclaim
        before = vram_mb()
        code, j = http("POST", "/free", timeout=120)
        time.sleep(3)
        after = vram_mb()
        results["free_reclaim"] = {"code": code, "vram_before_mb": before, "vram_after_mb": after,
                                   "freed_mb": before - after}
        log(f"/free: {before} -> {after} MiB")
    finally:
        results["phase"] = results.get("phase", "A")
        json.dump(results, open(os.path.join(OUTDIR, "r08_results.json"), "w"), indent=2, ensure_ascii=False)
        proc.terminate()
        try: proc.wait(timeout=30)
        except Exception: proc.kill()
        fh.close()
        log("serve stopped. results -> " + os.path.join(OUTDIR, "r08_results.json"))

if __name__ == "__main__":
    main()