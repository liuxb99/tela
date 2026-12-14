#!/usr/bin/env python3
# Assemble final MV from prod_nude/shots/s01..s42.mp4.
# Outputs (H.264 NVENC + AAC, faststart):
#   D:/AI-Work/huan/manzhusha_mv_o87.mp4        (burned subtitles)
#   D:/AI-Work/huan/manzhusha_mv_o87_nosub.mp4  (no subtitles)
# Video: 5109 frames @24fps = 212.875s; audio: original manzhusha.m4a.
import json, os, subprocess, sys

ROOT = r"D:\AI-Work\o87-dw\mv_nangong\prod_nude"
SHOTS = os.path.join(ROOT, "shots")
STATE = os.path.join(ROOT, "state.json")
MUSIC = r"D:\AI-Work\huan\manzhusha.m4a"
SRT = r"D:\AI-Work\huan\manzhusha_mv.srt"
FFMPEG = r"D:\AI-Work\tela-wt-int\native\build\sm89\ffmpeg.exe"
FFPROBE = r"D:\AI-Work\tela-wt-int\native\build\sm89\ffprobe.exe"
OUT_SUB = r"D:\AI-Work\huan\manzhusha_mv_o87.mp4"
OUT_NOSUB = r"D:\AI-Work\huan\manzhusha_mv_o87_nosub.mp4"
TRIM_S = "212.875"  # 5109 frames @ 24fps

def run(cmd, timeout=2400):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stderr[-600:]

def probe(path):
    import json as _j
    r = subprocess.run([FFPROBE, "-v", "error", "-show_entries",
                        "format=duration:stream=codec_name,width,height,nb_frames",
                        "-of", "json", path], capture_output=True, text=True, timeout=30)
    try:
        d = _j.loads(r.stdout)
        v = [s for s in d.get("streams", []) if s.get("codec_name") == "h264"][0]
        a = [s for s in d.get("streams", []) if s.get("codec_name") == "aac"]
        return {"duration": d["format"]["duration"], "video": v,
                "audio": a[0] if a else None}
    except Exception as e:
        return {"error": str(e), "raw": r.stdout[:200]}

def build_cmd(lst, out, vf=None):
    cmd = [FFMPEG, "-y", "-f", "concat", "-safe", "0", "-i", lst,
           "-t", TRIM_S, "-i", MUSIC, "-map", "0:v:0", "-map", "1:a:0"]
    if vf:
        cmd += ["-vf", vf]
    cmd += ["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "20",
            "-b:v", "0", "-profile:v", "high", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", out]
    return cmd

def main():
    with open(STATE, encoding="utf-8") as f:
        state = json.load(f)
    done = state["done"]
    ids = [f"s{i:02d}" for i in range(1, 43)]
    missing = [i for i in ids if i not in done or not os.path.exists(os.path.join(SHOTS, i + ".mp4"))]
    if missing:
        print("MISSING SHOTS:", missing)
        sys.exit(1)
    lst = os.path.join(ROOT, "concat.txt")
    with open(lst, "w", encoding="utf-8") as f:
        for i in ids:
            f.write("file '" + os.path.join(SHOTS, i + ".mp4").replace("\\", "/") + "'\n")
    print("assembling 42 shots ->", OUT_NOSUB)
    rc, err = run(build_cmd(lst, OUT_NOSUB))
    print("nosub rc=", rc)
    if rc != 0:
        print(err)
        sys.exit(2)
    srt_escaped = SRT.replace("\\", "/").replace(":", "\\:")
    style = ("FontName=Microsoft YaHei,FontSize=20,Bold=0,"
             "PrimaryColour=&H00FFFFFF,OutlineColour=&H78000000,"
             "BorderStyle=1,Outline=1.5,Shadow=0.5,MarginV=30")
    vf = f"subtitles='{srt_escaped}':force_style='{style}'"
    print("assembling 42 shots ->", OUT_SUB)
    rc, err = run(build_cmd(lst, OUT_SUB, vf=vf))
    print("sub rc=", rc)
    if rc != 0:
        print(err)
        sys.exit(3)
    for p in (OUT_NOSUB, OUT_SUB):
        info = probe(p)
        print(os.path.basename(p), json.dumps(info, ensure_ascii=False))

if __name__ == "__main__":
    main()