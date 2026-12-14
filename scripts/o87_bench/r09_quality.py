#!/usr/bin/env python3
# R09 CodecOPSD / quality optimization matrix — O87 two-stage production recipe.
# Same prompt/seed/ref across variants; each variant -> MP4 + PNG frame strip.
# Variants compare: baseline, bf16 upscaler, dense keyframes (interval=7),
# ref-tokens pcrg, ref-tokens codec (needs gazer build), direct single-stage.
import json, os, subprocess, sys, time, hashlib, shutil
from pathlib import Path

TELA = r"D:\AI-Work\tela-wt-upm\native\build\sm89\tela.exe"
FFMPEG = r"D:\AI-Work\tela-wt-upm\native\build\sm89\ffmpeg.exe"
FFPROBE = r"D:\AI-Work\tela-wt-upm\native\build\sm89\ffprobe.exe"
if not Path(FFPROBE).exists():
    FFMPEG = FFMPEG = r"D:\AI-Work\o87-release\good\ffmpeg.exe"
    FFPROBE = r"D:\AI-Work\o87-release\good\ffprobe.exe"
SPILL = r"D:\AI-Work\tela\spill"
OUT = Path(r"D:\AI-Work\o87-dw\bench\r09_quality")
OUT.mkdir(parents=True, exist_ok=True)
os.environ["TELA_MODELS"] = r"D:\AI-Work\tela\models"
SPEC = json.load(open(r"D:\AI-Work\o87-dw\inbox\o87-tela-mv-nangong-huxuan-01.json", encoding="utf-8"))
S01 = SPEC["shots"][0]
PROMPT = S01["prompt"]
REF = S01["ref"]
SEED = 42
# frame indices to extract (24fps): t=0.5s,1.5s,2.0s,2.5s,3.5s
FRAMES = [12, 36, 48, 60, 84]

def log(m):
    print(f"[r09 {time.strftime('%H:%M:%S')}] {m}", flush=True)

def sha256(p, n=16):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]

def probe(mp4):
    r = subprocess.run([FFPROBE, "-v", "error", "-i", str(mp4),
        "-show_entries", "stream=codec_type,codec_name,width,height,nb_frames,r_frame_rate",
        "-of", "json"], capture_output=True, text=True, timeout=60)
    streams = json.loads(r.stdout).get("streams", [])
    v = next((s for s in streams if s.get("codec_type") == "video"), {})
    a = next((s for s in streams if s.get("codec_type") == "audio"), None)
    return {"w": int(v.get("width", 0)), "h": int(v.get("height", 0)),
            "frames": int(v.get("nb_frames", 0) or 0), "audio": bool(a),
            "vcodec": v.get("codec_name"), "acodec": (a or {}).get("codec_name")}

def base_cmd(extra):
    c = [TELA, "render", "--preset", "anyflow2-ref2va",
         "--quant", "dit=int8", "--quant", "text=int8",
         "--audio", "generate", "--size", "672x384", "--frames", "124",
         "--seed", str(SEED), "--prompt", PROMPT, "--ref", REF,
         "--upscaler", "relayvsr", "--vram-budget", "auto",
         "--spill-dir", SPILL]
    c += extra
    return c

VARIANTS = [
    ("base",      base_cmd([])),
    ("up_bf16",   base_cmd(["--upscaler", "relayvsr:quant=bf16"])),
    ("up_int7",   base_cmd(["--upscaler", "relayvsr:interval=7"])),
    ("pcrg",      base_cmd(["--ref-tokens", "pcrg"])),
    ("codec",     base_cmd(["--ref-tokens", "codec:0.3",
                            "--lora", "codecopsd_minimax_h3_ref2va.safetensors:1.0:ref"])),
    ("direct",    [TELA, "render", "--preset", "anyflow2-ref2va",
                   "--quant", "dit=int8", "--quant", "text=int8",
                   "--audio", "generate", "--size", "1344x768", "--frames", "124",
                   "--seed", str(SEED), "--prompt", PROMPT, "--ref", REF,
                   "--vram-budget", "auto", "--spill-dir", SPILL]),
]

def run_variant(name, cmd):
    mp4 = OUT / f"{name}.mp4"
    log(f"{name}: start")
    t0 = time.time()
    r = subprocess.run(cmd + ["-o", str(mp4)], capture_output=True, text=True, timeout=1800)
    wall = time.time() - t0
    if r.returncode != 0 or not mp4.exists():
        err = (r.stderr or r.stdout or "")[-400:]
        no_gazer = "built without patched FFmpeg" in err
        log(f"{name}: FAIL rc={r.returncode} wall={wall:.0f}s gazer_missing={no_gazer}")
        return {"tag": name, "ok": False, "rc": r.returncode, "wall_s": round(wall, 1),
                "gazer_missing": no_gazer, "err": err}
    info = probe(mp4)
    # extract PNG frames
    pngs = []
    for fi in FRAMES:
        png = OUT / f"{name}_f{fi:03d}.png"
        subprocess.run([FFMPEG, "-y", "-v", "error", "-i", str(mp4),
                        "-vf", f"select=eq(n\\,{fi})", "-vframes", "1", str(png)],
                       capture_output=True, timeout=120)
        if png.exists():
            pngs.append(str(png))
    res = {"tag": name, "ok": True, "wall_s": round(wall, 1),
           "sha256": sha256(mp4), **info, "pngs": pngs}
    log(f"{name}: done wall={res['wall_s']}s {info['w']}x{info['h']}f{info['frames']} audio={info['audio']}")
    return res

def contact_sheet(results):
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        log("PIL missing, skip contact sheet")
        return None
    ok = [r for r in results if r["ok"] and r["pngs"]]
    if len(ok) < 2:
        return None
    sheet = OUT / "contact_sheet.png"
    cell_w, cell_h = 336, 192
    lab_h = 22
    cols = len(ok)
    rows = len(FRAMES)
    img = Image.new("RGB", (cols * cell_w, rows * (cell_h + lab_h)), (20, 20, 24))
    d = ImageDraw.Draw(img)
    for ci, r in enumerate(ok):
        d.text((ci * cell_w + 6, 4), f"{r['tag']} ({r['wall_s']}s)", fill=(255, 220, 120))
        for ri, png in enumerate(r["pngs"]):
            try:
                im = Image.open(png).resize((cell_w, cell_h))
                img.paste(im, (ci * cell_w, ri * (cell_h + lab_h) + lab_h))
            except Exception:
                pass
    img.save(sheet)
    log(f"contact sheet -> {sheet}")
    return str(sheet)

def main():
    results = []
    for name, cmd in VARIANTS:
        results.append(run_variant(name, cmd))
    sheet = contact_sheet(results)
    out = {"variants": results, "contact_sheet": sheet,
           "prompt": PROMPT[:200], "seed": SEED, "ref": REF}
    (OUT / "r09_results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    oks = sum(1 for r in results if r["ok"])
    log(f"R09 DONE {oks}/{len(results)} variants ok")

if __name__ == "__main__":
    main()