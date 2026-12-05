"""Build the clips json for the multi-block dance MV (blocks A/B/C from the
original MV timeline), then hand it to mvpipe assemble.

Each block is a contiguous run of 124-frame windows sampled from source.mp4;
blocks are separated by narrative scenes, so the assembler will report the
inter-block jumps as intentional splices ("cut": true) while keeping the
original audio continuous inside every block.

Usage:
    python mvpipe/build_dance_mv.py --tags wA,wB,wC --out r14/mv_dance_full.mp4
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

RD = Path(__file__).resolve().parents[1]
STATE_DIR = RD / "r14"
WINDOWS_ROOT = RD / "r14" / "windows"


def load_state(tag):
    p = STATE_DIR / ("windows_%s.json" % tag)
    if not p.exists():
        raise SystemExit("missing state: %s" % p)
    st = json.loads(p.read_text(encoding="utf-8"))
    out = []
    for w in st.get("windows", []):
        if "tela" not in (w.get("stages") or {}):
            raise SystemExit("window %s (%s) has no tela stage yet" % (w.get("name"), tag))
        clip = WINDOWS_ROOT / tag / w["name"] / ("tela_%s_%s.mp4" % (w["name"], tag))
        if not clip.exists():
            raise SystemExit("missing clip: %s" % clip)
        out.append({"name": w["name"], "tag": tag, "t": round(float(w["t"]), 6),
                    "clip": str(clip), "frames": 124})
    return st, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", default="wA,wB,wC")
    ap.add_argument("--out", default="r14/mv_dance_full.mp4")
    ap.add_argument("--clips-json", default="r14/clips_dance_mv.json")
    ap.add_argument("--assemble", action="store_true", help="run mvpipe assemble right away")
    args = ap.parse_args()

    tags = [t.strip() for t in args.tags.split(",") if t.strip()]
    clips = []
    src = None
    for tag in tags:
        st, ws = load_state(tag)
        src = src or st.get("src")
        clips.extend(ws)

    clips.sort(key=lambda c: c["t"])
    step = 124 / 24.0
    for i in range(1, len(clips)):
        gap = clips[i]["t"] - clips[i - 1]["t"]
        # contiguous inside a block, a marked jump between blocks
        clips[i]["cut"] = abs(gap - step) > (0.5 / 24.0)
        clips[i]["gap_s"] = round(gap - step, 6)

    payload = {"src": src, "fps": 24, "frames": 124, "width": 1344, "height": 768,
               "clips": clips}
    out_json = RD / args.clips_json
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")

    total = 124 * len(clips)
    print("clips: %d  frames: %d  dur: %.3fs" % (len(clips), total, total / 24.0))
    for c in clips:
        print("  %-6s t=%9.6f cut=%-5s %s" % (c["name"], c["t"], c.get("cut"), c["clip"]))
    print("-> %s" % out_json)

    if args.assemble:
        cmd = [sys.executable, str(RD / "mvpipe" / "mvpipe.py"), "assemble",
               "--tag", "danceMV", "--windows", str(out_json), "--out", args.out,
               "--allow-gaps", "--mark-gaps-cut"]
        print("run:", " ".join(cmd))
        rc = subprocess.call(cmd, cwd=str(RD))
        raise SystemExit(rc)


if __name__ == "__main__":
    main()
