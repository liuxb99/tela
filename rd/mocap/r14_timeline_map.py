"""r14_timeline_map.py -- locate each r11 shot clip on the ORIGINAL dance timeline.

Method: decode the original dance (source.mp4) and each shot's guide.wav to 16 kHz mono,
then normalized cross-correlation over a coarse grid + parabolic refine.
Writes rd/r14/timeline_map.json : [{idx, wav, wav_dur, offset_s, score}]
and prints a sorted table.
"""
import json, subprocess, sys, pathlib
import numpy as np
from scipy.signal import fftconvolve

RD = pathlib.Path(r'D:\AI-Design\tela-native\rd')
SRC = pathlib.Path(r'D:\AI-Design\mp4\oda\repro-spider-20261119\source.mp4')
OUT = RD / 'r14'
SR = 16000
TMP = OUT / 'tmp_audio'
TMP.mkdir(parents=True, exist_ok=True)


def decode(path, sr=SR):
    cmd = ['ffmpeg', '-v', 'error', '-i', str(path), '-ac', '1', '-ar', str(sr),
           '-f', 'f32le', '-']
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32)


def ncc_search(hay, needle):
    """return (offset_seconds, score) maximizing normalized cross-correlation."""
    n = len(needle)
    if n >= len(hay):
        raise ValueError('needle longer than haystack')
    # normalize
    m = needle.mean()
    nd = needle - m
    nrm = np.sqrt(np.dot(nd, nd)) + 1e-9
    # sliding sums for local mean/var of hay
    csum = np.concatenate([[0.0], np.cumsum(hay)])
    csum2 = np.concatenate([[0.0], np.cumsum(hay.astype(np.float64) ** 2)])
    mean = (csum[n:] - csum[:-n]) / n
    var = (csum2[n:] - csum2[:-n]) / n - mean ** 2
    std = np.sqrt(np.clip(var, 1e-12, None))
    corr = fftconvolve(hay, nd[::-1], mode='valid')          # dot(hay[i:i+n], nd)
    score = corr / (std * nrm + 1e-9)
    i = int(np.argmax(score))
    return i / SR, float(score[i])


def main():
    print('decoding original dance...', flush=True)
    src = decode(SRC)
    print(f'  source audio {len(src)/SR:.2f}s', flush=True)
    manifest = json.loads((RD / 'r11' / 'manifest.json').read_text(encoding='utf-8'))
    rows = []
    for m in manifest:
        wav = m.get('guide') or ''
        p = pathlib.Path(wav) if wav else None
        if not p or not p.exists():
            rows.append({'idx': m['idx'], 'wav': wav, 'offset_s': None, 'score': None,
                         'wav_dur': None, 'note': 'no guide.wav'})
            continue
        w = decode(p)
        off, sc = ncc_search(src, w)
        rows.append({'idx': m['idx'], 'wav': str(p), 'wav_dur': round(len(w) / SR, 3),
                     'offset_s': round(off, 3), 'score': round(sc, 4)})
        print(f"shot {m['idx']:2d}  off={off:8.3f}s  score={sc:.3f}  dur={len(w)/SR:.2f}s", flush=True)
    (OUT / 'timeline_map.json').write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding='utf-8')
    print('\n--- sorted by offset ---')
    for r in sorted([r for r in rows if r['offset_s'] is not None], key=lambda r: r['offset_s']):
        print(f"t={r['offset_s']:8.3f}  shot {r['idx']:2d}  score {r['score']:.3f}  dur {r['wav_dur']}")
    print('\nwrote', OUT / 'timeline_map.json')


if __name__ == '__main__':
    main()
