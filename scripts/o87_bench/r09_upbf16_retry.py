#!/usr/bin/env python3
# R09 up_bf16 retry: wait for converted BF16 upscaler ckpt, render same spec as r09 base,
# extract PNGs, update r09_results.json entry, regenerate contact sheet.
import json, os, subprocess, sys, time, hashlib
from pathlib import Path

sys.path.insert(0, r"D:\AI-Work\o87-dw")
os.environ["TELA_MODELS"] = r"D:\AI-Work\tela\models"

TELA = r"D:\AI-Work\tela-wt-upm\native\build\sm89\tela.exe"
OUT = Path(r"D:\AI-Work\o87-dw\bench\r09_quality")
DST = Path(r"D:\AI-Work\tela\models\upscale_models\relayvsr_x2_lightx2v_bf16.safetensors")
SPILL = r"D:\AI-Work\tela\spill"
SEED = 42
FRAMES = [12, 36, 48, 60, 84]

SPEC = json.load(open(r"D:\AI-Work\o87-dw\inbox\o87-tela-mv-nangong-huxuan-01.json", encoding="utf-8"))
S01 = SPEC["shots"][0]
PROMPT, REF = S01["prompt"], S01["ref"]

def log(m): print(f"[r09b {time.strftime('%H:%M:%S')}] {m}", flush=True)

def sha256(p, n=16):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""): h.update(chunk)
    return h.hexdigest()[:n]

def probe(mp4):
    ffprobe = r"D:\AI-Work\tela-wt-int\native\build\sm89\ffprobe.exe"
    if not Path(ffprobe).exists():
        ffprobe = r"D:\AI-Work\o87-release\good\ffprobe.exe"
    r = subprocess.run([ffprobe, "-v", "error", "-i", str(mp4),
        "-show_entries", "stream=codec_type,codec_name,width,height,nb_frames,r_frame_rate",
        "-of", "json"], capture_output=True, text=True, timeout=60)
    streams = json.loads(r.stdout).get("streams", [])
    v = next((s for s in streams if s.get("codec_type") == "video"), {})
    a = next((s for s in streams if s.get("codec_type") == "audio"), None)
    return {"w": int(v.get("width", 0)), "h": int(v.get("height", 0)),
            "frames": int(v.get("nb_frames", 0) or 0), "audio": bool(a),
            "vcodec": v.get("codec_name"), "acodec": (a or {}).get("codec_name")}

# wait for conversion output
t0 = time.time()
while not DST.exists() or time.time() - t0 < 20:
    if DST.exists():
        break
    if time.time() - t0 > 1500:
        log("timeout waiting for converted ckpt"); sys.exit(3)
    time.sleep(15)
log(f"ckpt ready: {DST.stat().st_size/1e9:.2f} GB")

# sanity: header keys must be tela-format (self_attn)
import struct
with open(DST, "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(n))
keys = [k for k in hdr if k != "__metadata__"]
assert any("self_attn.q" in k for k in keys), f"no self_attn.q keys: {keys[:5]}"
log(f"header ok: {len(keys)} tensors, metadata={hdr.get('__metadata__')}")

cmd = [TELA, "render", "--preset", "anyflow2-ref2va",
       "--quant", "dit=int8", "--quant", "text=int8",
       "--audio", "generate", "--size", "672x384", "--frames", "124",
       "--seed", str(SEED), "--prompt", PROMPT, "--ref", REF,
       "--upscaler", str(DST), "--vram-budget", "auto", "--spill-dir", SPILL]
mp4 = OUT / "up_bf16.mp4"
log("up_bf16: start render")
t0 = time.time()
r = subprocess.run(cmd + ["-o", str(mp4)], capture_output=True, text=True, timeout=3600)
wall = time.time() - t0
if r.returncode != 0 or not mp4.exists():
    err = (r.stderr or r.stdout or "")[-500:]
    log(f"up_bf16: FAIL rc={r.returncode} wall={wall:.0f}s")
    log(err)
    # retry once with explicit quant=bf16 suffix
    cmd2 = cmd[:-2] + [str(DST) + ":quant=bf16"] + cmd[-2:]
    log("retry with :quant=bf16 suffix")
    t0 = time.time()
    r = subprocess.run(cmd2 + ["-o", str(mp4)], capture_output=True, text=True, timeout=3600)
    wall = time.time() - t0
    if r.returncode != 0 or not mp4.exists():
        log("up_bf16: FAIL again rc=%s\n%s" % (r.returncode, (r.stderr or r.stdout or "")[-500:]))
        sys.exit(1)
info = probe(mp4)
pngs = []
ffm = r"D:\AI-Work\tela-wt-upm\native\build\sm89\ffmpeg.exe"
if not Path(ffm).exists(): ffm = r"D:\AI-Work\o87-release\good\ffmpeg.exe"
for fi in FRAMES:
    png = OUT / f"up_bf16_f{fi:03d}.png"
    subprocess.run([ffm, "-y", "-v", "error", "-i", str(mp4),
                    "-vf", f"select=eq(n\\,{fi})", "-vframes", "1", str(png)],
                   capture_output=True, timeout=120)
    if png.exists(): pngs.append(str(png))
res = {"tag": "up_bf16", "ok": True, "rc": 0, "wall_s": round(wall, 1),
       "sha256": sha256(mp4), **info, "pngs": pngs, "note": "converted BF16 ckpt retry"}
log(f"up_bf16: done wall={res['wall_s']}s {info['w']}x{info['h']}f{info['frames']}")

# update r09_results.json
rj = OUT / "r09_results.json"
data = json.loads(rj.read_text(encoding="utf-8"))
data["variants"] = [v for v in data["variants"] if v.get("tag") != "up_bf16"] + [res]
data["variants"].sort(key=lambda v: ["base", "up_bf16", "up_int7", "pcrg", "codec", "direct"].index(v["tag"]) if v["tag"] in ["base","up_bf16","up_int7","pcrg","codec","direct"] else 99)
rj.write_text(json.dumps(data, indent=1), encoding="utf-8")
log("r09_results.json updated")

# regenerate contact sheet (same layout as r09_quality.contact_sheet)
try:
    from PIL import Image, ImageDraw
    ok = [v for v in data["variants"] if v["ok"] and v.get("pngs")]
    sheet = OUT / "contact_sheet.png"
    cell_w, cell_h, lab_h = 336, 192, 22
    img = Image.new("RGB", (len(ok) * cell_w, len(FRAMES) * (cell_h + lab_h)), (20, 20, 24))
    d = ImageDraw.Draw(img)
    for ci, v in enumerate(ok):
        d.text((ci * cell_w + 6, 4), f"{v['tag']} ({v['wall_s']}s)", fill=(255, 220, 120))
        for ri, png in enumerate(v["pngs"]):
            try:
                im = Image.open(png).resize((cell_w, cell_h))
                img.paste(im, (ci * cell_w, ri * (cell_h + lab_h) + lab_h))
            except Exception: pass
    img.save(sheet)
    log(f"contact sheet -> {sheet}")
except ImportError:
    log("PIL missing, skip contact sheet")
log("R09b DONE")