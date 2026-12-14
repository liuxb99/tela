#!/usr/bin/env python3
# MV production driver — o87-production serve mode, chained generation, resume-safe.
# Usage:
#   py mv_serve_batch.py                    # render all not-done shots in order
#   py mv_serve_batch.py --only s04         # render one shot (smoke)
#   py mv_serve_batch.py --force s05,s09    # re-render listed shots (seed offset by attempt)
import json, os, subprocess, sys, time, hashlib, shutil, urllib.request, urllib.error

ROOT = r"D:\AI-Work\o87-dw\mv_nangong\prod_nude"
SPEC = os.path.join(ROOT, "shots.json")
STATE = os.path.join(ROOT, "state.json")
RUNLOG = os.path.join(ROOT, "run_log.jsonl")
OUTDIR = os.path.join(ROOT, "shots")
TAILDIR = os.path.join(ROOT, "tails")
FRAMESDIR = os.path.join(ROOT, "qa_frames")
WORKDIR = os.path.join(ROOT, "work")

TELA = r"D:\AI-Work\tela-wt-upm\native\build\sm89\tela.exe"
FFPROBE = r"D:\AI-Work\tela-wt-int\native\build\sm89\ffprobe.exe"
FFMPEG = r"D:\AI-Work\tela-wt-int\native\build\sm89\ffmpeg.exe"
MODELS = r"D:\AI-Work\tela\models"
SPILL = r"D:\AI-Work\tela\spill"
PORT = 8765
BASE = f"http://127.0.0.1:{PORT}"
SERVE_LOG = os.path.join(ROOT, "serve.log")

def log(msg):
    print(f"[mv {time.strftime('%H:%M:%S')}] {msg}", flush=True)

def http(method, path, body=None, timeout=60):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, method=method)
    if data:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            payload = r.read()
            return r.status, json.loads(payload)
    except urllib.error.HTTPError as e:
        payload = e.read()
        try:
            return e.code, json.loads(payload)
        except Exception:
            return e.code, {"raw": payload[:400].decode(errors="replace")}
    except Exception as e:
        return -1, {"error": str(e)}

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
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

def disk_free_gb(path):
    try:
        u = shutil.disk_usage(path)
        return round(u.free / (1 << 30), 1)
    except Exception:
        return -1

def serve_ready():
    code, _ = http("GET", "/readyz", timeout=5)
    return code == 200

def start_serve():
    os.makedirs(WORKDIR, exist_ok=True)
    env = dict(os.environ)
    env["TELA_MODELS"] = MODELS
    cmd = [TELA, "serve", "--preset", "anyflow2-ref2va",
           "--quant", "dit=int8", "--quant", "text=int8", "--audio", "generate",
           "--vram-budget", "auto", "--spill-dir", SPILL,
           "--listen", f"127.0.0.1:{PORT}", "--work-dir", WORKDIR,
           "--allow-local-paths", "--log-format", "json"]
    log(f"starting serve: {' '.join(cmd[2:])}")
    fh = open(SERVE_LOG, "ab")
    proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)
    t0 = time.time()
    while time.time() - t0 < 600:
        if serve_ready():
            log(f"serve ready in {time.time()-t0:.0f}s (pid {proc.pid})")
            return True
        if proc.poll() is not None:
            log(f"serve exited early rc={proc.poll()} — check {SERVE_LOG}")
            return False
        time.sleep(3)
    log("serve ready timeout 600s")
    return False

def ensure_serve():
    if serve_ready():
        log("serve already ready")
        return True
    return start_serve()

def load_state():
    if os.path.exists(STATE):
        with open(STATE, encoding="utf-8") as f:
            return json.load(f)
    return {"done": {}, "tail": None, "attempts": {}, "neg_ok": None, "dual_ok": None}

def save_state(state):
    tmp = STATE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=1)
    os.replace(tmp, STATE)

def append_runlog(rec):
    with open(RUNLOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

def build_prompt(shot, spec):
    if shot["type"] == "dancer":
        return f"{shot['framing']}, {spec['char']}, {shot['action']}, {spec['scene_colonnade']}, {spec['style']}"
    return f"{shot['framing']}, {shot['action']}, {spec['style']}"

def extract_tail(mp4, tail_png):
    r = subprocess.run([FFMPEG, "-y", "-sseof", "-0.15", "-i", mp4,
                        "-frames:v", "1", "-update", "1", tail_png],
                       capture_output=True, text=True, timeout=60)
    return os.path.exists(tail_png)

def render_shot(shot, spec, seed, refs, state):
    """POST one job, poll, download, probe, tail. Returns record dict."""
    prompt = build_prompt(shot, spec)
    options = ["size=672x384", "upscaler=relayvsr", "ref-tokens=pcrg"]
    body = {"prompt": prompt, "frames": 124, "seed": seed,
            "options": options, "refs": refs}
    if state.get("neg_ok") is not False:
        body["prompt-neg"] = spec["prompt_neg"]
    t0 = time.time()
    code, j = http("POST", "/v1/videos", body, timeout=60)
    if code == 400 and state.get("neg_ok") is not False:
        log("  POST 400 — retrying without prompt-neg")
        state["neg_ok"] = False
        body.pop("prompt-neg", None)
        code, j = http("POST", "/v1/videos", body, timeout=60)
    if code not in (200, 201, 202):
        return {"ok": False, "stage": "post", "code": code, "error": str(j)[:300],
                "wall_s": round(time.time() - t0, 1)}
    job_id = j.get("id")
    peak = 0
    while True:
        time.sleep(2)
        code, st = http("GET", f"/v1/videos/{job_id}", timeout=30)
        peak = max(peak, vram_mb())
        status = st.get("status")
        if status == "completed":
            wall = time.time() - t0
            mp4 = os.path.join(OUTDIR, shot["id"] + ".mp4")
            with urllib.request.urlopen(urllib.request.Request(
                    BASE + f"/v1/videos/{job_id}/content"), timeout=300) as r:
                with open(mp4, "wb") as f:
                    f.write(r.read())
            info = probe(mp4)
            bd = st.get("tela") or {}
            tail_png = os.path.join(TAILDIR, shot["id"] + "_tail.png")
            tail_ok = extract_tail(mp4, tail_png)
            return {"ok": True, "job_id": job_id, "wall_s": round(wall, 1),
                    "vram_peak_mb": peak, "sha256": sha256(mp4)[:16],
                    "tail": tail_png if tail_ok else None, **info,
                    "wall_ms": bd.get("wall_ms"), "dit_ms": bd.get("dit_ms"),
                    "encode_ms": bd.get("encode_ms"), "decode_ms": bd.get("decode_ms"),
                    "io_ms": bd.get("io_ms")}
        if status == "failed":
            return {"ok": False, "stage": "render", "job_id": job_id,
                    "error": str(st.get("error"))[:300], "wall_s": round(time.time() - t0, 1)}
        if time.time() - t0 > 1200:
            return {"ok": False, "stage": "poll", "error": f"timeout status={status}",
                    "wall_s": round(time.time() - t0, 1)}

def main():
    args = sys.argv[1:]
    only = None
    force = []
    if "--only" in args:
        only = args[args.index("--only") + 1]
    if "--force" in args:
        force = [s.strip() for s in args[args.index("--force") + 1].split(",")]

    for d in (OUTDIR, TAILDIR, FRAMESDIR, WORKDIR):
        os.makedirs(d, exist_ok=True)
    with open(SPEC, encoding="utf-8") as f:
        spec = json.load(f)
    state = load_state()
    log(f"disk free: {disk_free_gb(ROOT)} GB")

    shots = spec["shots"]
    if only:
        todo = [s for s in shots if s["id"] == only]
    else:
        todo = [s for s in shots if s["id"] in force or s["id"] not in state["done"]]
    if not todo:
        log("nothing to do — all shots done")
        return
    log(f"{len(todo)} shot(s) to render: {[s['id'] for s in todo]}")

    if not ensure_serve():
        log("FATAL: serve not ready")
        sys.exit(2)

    char_ref = spec["meta"]["char_ref"] + ":672x384"
    seed_base = spec["meta"]["seed_base"]
    seed_step = spec["meta"]["seed_step"]
    failures = []
    total_t0 = time.time()

    for shot in todo:
        idx = next(i for i, s in enumerate(shots) if s["id"] == shot["id"])
        attempt = state["attempts"].get(shot["id"], 0) + (1 if shot["id"] in force else 0)
        seed = seed_base + idx * seed_step + attempt * 1000

        # refs: char anchor + chained tail when available
        tail = state.get("tail")
        refs = [char_ref]
        if tail and os.path.exists(tail):
            if shot["type"] == "dancer":
                refs = [char_ref, tail + ":672x384"] if state.get("dual_ok") is not False else [tail + ":672x384"]
            else:
                refs = [tail + ":672x384"]
        elif shot["type"] == "broll" and not tail:
            refs = [char_ref]

        log(f"{shot['id']} ({shot['type']}) seed={seed} attempt={attempt} refs={len(refs)}")
        rec = render_shot(shot, spec, seed, refs, state)

        # dual-ref probe: if this was the first dual attempt and it 400'd, remember
        if len(refs) == 2 and not rec["ok"] and rec.get("code") == 400:
            state["dual_ok"] = False
            log("  dual-ref rejected — falling back to tail-only chaining")
            rec = render_shot(shot, spec, seed, [refs[1]], state)

        rec.update({"id": shot["id"], "type": shot["type"], "seed": seed,
                    "attempt": attempt, "refs": refs,
                    "ts": time.strftime("%Y-%m-%dT%H:%M:%S")})
        append_runlog(rec)
        state["attempts"][shot["id"]] = attempt
        if rec["ok"]:
            state["done"][shot["id"]] = rec
            if rec.get("tail"):
                state["tail"] = rec["tail"]
            log(f"  OK wall={rec['wall_s']}s dit={rec.get('dit_ms')}ms vram={rec['vram_peak_mb']}MiB {rec['w']}x{rec['h']}x{rec['frames']}f")
        else:
            failures.append(shot["id"])
            log(f"  FAIL stage={rec.get('stage')} {rec.get('error','')[:160]}")
        save_state(state)

    log(f"batch pass done in {(time.time()-total_t0)/60:.1f} min — failures: {failures or 'none'}")

if __name__ == "__main__":
    main()