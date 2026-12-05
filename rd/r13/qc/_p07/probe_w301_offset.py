"""Identify which source time window wA/w301/clip.mp4 actually came from.

Method: decode the clip's frames, then for a grid of candidate source offsets compute
mean absolute pixel difference on a coarse 64x36 gray image (content fingerprint),
plus RMS-audio envelope correlation, and report the best match.
"""
import pathlib, subprocess, sys
import numpy as np

FFMPEG = r"C:\msys64\ucrt64\bin\ffmpeg.exe"
SRC = pathlib.Path(r"D:\AI-Design\mp4\oda\repro-spider-20261119\source.mp4")
CLIP = pathlib.Path(r"D:\AI-Design\tela-native\rd\r14\windows\wA\w301\clip.mp4")


def probe(path):
    out = subprocess.run([r"C:\msys64\ucrt64\bin\ffprobe.exe", "-v", "error", "-show_entries",
                          "stream=width,height,r_frame_rate,nb_frames,duration,codec_type",
                          "-of", "default=nw=1", str(path)], capture_output=True, text=True).stdout
    return out.strip()


def gray_frames(path, w=64, h=36, fps=24, n=None):
    cmd = [FFMPEG, "-v", "error", "-i", str(path), "-vf", f"fps={fps},scale={w}:{h},format=gray"]
    if n:
        cmd += ["-frames:v", str(n)]
    cmd += ["-f", "rawvideo", "-"]
    raw = subprocess.run(cmd, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w).astype(np.float32)


def audio_env(path, fps=24):
    cmd = [FFMPEG, "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", "16000",
           "-f", "s16le", "-"]
    raw = subprocess.run(cmd, capture_output=True).stdout
    x = np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0
    hop = 16000 // fps
    n = len(x) // hop
    return np.sqrt((x[: n * hop].reshape(n, hop) ** 2).mean(1) + 1e-12)


def corr(a, b):
    n = min(len(a), len(b))
    a, b = a[:n] - a[:n].mean(), b[:n] - b[:n].mean()
    d = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / d) if d > 1e-9 else float("nan")


print("--- clip ---"); print(probe(CLIP))
clip = gray_frames(CLIP)
print("clip frames", len(clip), "mean", clip.mean().round(2))
env_clip = audio_env(CLIP)
print("clip audio rms frames", len(env_clip), "median", np.median(env_clip).round(4))

rows = []
for t in np.arange(40.0, 70.001, 1.0):
    s = gray_frames(SRC, fps=24, n=None)
    # NOTE: decoding whole source each time is too slow; handled below with a single decode
    break

# single decode of block A region 40..70s
cmd = [FFMPEG, "-v", "error", "-ss", "38.0", "-i", str(SRC), "-t", "34.0",
       "-vf", "fps=24,scale=64:36,format=gray", "-f", "rawvideo", "-"]
raw = subprocess.run(cmd, capture_output=True).stdout
src = np.frombuffer(raw, np.uint8).reshape(-1, 36, 64).astype(np.float32)
print("source block frames", len(src), "t0=38.0s")

k = min(len(clip), 24)
cf = clip[:k]
for off in range(0, len(src) - k + 1):
    d = float(np.abs(src[off:off + k] - cf).mean())
    rows.append((d, 38.0 + off / 24.0))
rows.sort()
print("\nbest pixel matches (MAD, t_source):")
for d, t in rows[:6]:
    print(f"  MAD {d:6.2f}  t={t:7.3f}s")

# audio: align clip audio env to source audio env (coarse)
cmd = [FFMPEG, "-v", "error", "-ss", "38.0", "-i", str(SRC), "-t", "34.0",
       "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "-"]
raw = subprocess.run(cmd, capture_output=True).stdout
x = np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0
hop = 16000 // 24
n = len(x) // hop
se = np.sqrt((x[: n * hop].reshape(n, hop) ** 2).mean(1) + 1e-12)
best = []
for off in range(0, len(se) - len(env_clip) + 1):
    best.append((corr(se[off:off + len(env_clip)], env_clip), 38.0 + off / 24.0))
best.sort(reverse=True)
print("\nbest audio-env matches (r, t_source):")
for r, t in best[:6]:
    print(f"  r {r:+.4f}  t={t:7.3f}s")
