import os, urllib.request, sys
from pathlib import Path

# load HF token from hermes .env
tok = None
for line in open(os.path.expandvars(r"%LOCALAPPDATA%\hermes\.env"), encoding="utf-8"):
    line = line.strip()
    if line.startswith("HF_TOKEN="):
        tok = line.split("=", 1)[1].strip().strip('"').strip("'")
if not tok:
    sys.exit("no HF_TOKEN")

url = "https://huggingface.co/lightx2v/RelayVSR_X2/resolve/main/wan_x2.safetensors"
dst = Path(r"D:\AI-Work\tela\models\upscale_models\relayvsr_x2_lightx2v_wan_bf16.safetensors")
tmp = dst.with_suffix(".part")
req = urllib.request.Request(url, headers={"Authorization": f"Bearer {tok}", "User-Agent": "Mozilla/5.0"})
with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
    total = int(r.headers.get("Content-Length", 0))
    done = 0
    while True:
        chunk = r.read(1 << 22)
        if not chunk:
            break
        f.write(chunk)
        done += len(chunk)
        if done % (200 << 20) < (1 << 22):
            print(f"{done/1e9:.2f}/{total/1e9:.2f} GB", flush=True)
tmp.rename(dst)
print("DONE", dst, dst.stat().st_size)