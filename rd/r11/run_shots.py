# -*- coding: utf-8 -*-
"""R11 驗收執行器：讀 manifest，串行 POST /render，ffprobe 驗證，寫 results.json。"""
import sys, pathlib, json, os, time, math, argparse, subprocess, urllib.request
try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
ENDPOINT = 'http://127.0.0.1:8765/render'

def ffprobe_video(path):
    r = subprocess.run(['ffprobe', '-v', 'error', '-count_frames',
                        '-show_entries',
                        'stream=codec_type,codec_name,nb_read_frames,width,height:format=duration',
                        '-print_format', 'json', path], capture_output=True)
    try:
        j = json.loads(r.stdout.decode('utf-8', 'replace') or '{}')
    except Exception:
        return None
    streams = j.get('streams') or []
    st = next((s for s in streams if s.get('codec_type') == 'video'), {})
    audio = next((s for s in streams if s.get('codec_type') == 'audio'), None)
    dur = (j.get('format') or {}).get('duration')
    return dict(nb_frames=st.get('nb_read_frames'), w=st.get('width'),
                h=st.get('height'), duration_s=float(dur) if dur else None,
                audio=audio.get('codec_name') if audio else None)

def median(xs):
    xs = sorted(xs)
    if not xs:
        return None
    n = len(xs)
    return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2

def p95(xs):
    xs = sorted(xs)
    if not xs:
        return None
    k = 0.95 * (len(xs) - 1)
    f, c = int(math.floor(k)), int(math.ceil(k))
    return xs[f] if f == c else xs[f] + (xs[c] - xs[f]) * (k - f)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', action='store_true', help='只印計畫，不 POST')
    args = ap.parse_args()

    man = json.load(open(HERE + '/manifest.json', encoding='utf-8'))
    results = []
    for m in man:
        frames = min(int(m['orig_nb_frames']), 124)
        refs = [m['ref']]
        if m.get('guide'):
            refs.append(m['guide'])
        body = dict(prompt=m['prompt'], refs=refs, size='832x480',
                    frames=frames, seed=m['seed'], cfg=5.0, audio=m['audio'],
                    out=(pathlib.Path(m['out']) / 'out_r11.mp4').as_posix() if not m['out'].endswith('.mp4') else m['out'],
                    request=f"r11-{m['idx']:02d}-{m['job_id'][:20]}-{int(time.time())}")
        if args.dry_run:
            print(f"[dry-run] {m['idx']:02d} POST {ENDPOINT} "
                  f"audio={m['audio']} frames={frames} seed={m['seed']} "
                  f"guide={'yes' if m.get('guide') else 'null'} out={m['out']}")
            continue
        t0 = time.time()
        code, resp_ms, note, timing = None, None, '', None
        try:
            req = urllib.request.Request(
                ENDPOINT, data=json.dumps(body, ensure_ascii=False).encode('utf-8'),
                headers={'Content-Type': 'application/json'}, method='POST')
            with urllib.request.urlopen(req, timeout=900) as r:
                code = r.status
                raw = r.read().decode('utf-8', 'replace')
            try:
                rd = json.loads(raw)
                resp_ms = rd.get('wall_ms')
                timing = {k: rd.get(k) for k in ('encode_ms','dit_ms','sample_ms','decode_ms','pack_ms')}
            except Exception:
                timing = None
                note = 'resp_not_json:' + raw[:120]
        except Exception as e:
            note = type(e).__name__ + ':' + str(e)[:160]
            try:
                if hasattr(e, 'read'):
                    note += '|body:' + e.read().decode('utf-8', 'replace')[:300]
            except Exception:
                pass
        wall = round(time.time() - t0, 2)
        outp = (pathlib.Path(m['out']) / 'out_r11.mp4').as_posix() if not m['out'].endswith('.mp4') else m['out']
        v = ffprobe_video(outp) if os.path.isfile(outp) else None
        audio_ok = (m['audio'] != 'forced') or bool(v and v.get('audio'))
        rec = dict(idx=m['idx'], job_id=m['job_id'], audio=m['audio'],
                   frames_req=frames, http_code=code, wall_s=wall,
                   resp_elapsed_ms=resp_ms, timing=timing, note=note, out=outp,
                   verify=v, ok=bool(v and v.get('duration_s') and str(v.get('nb_frames', '')).isdigit()
                                    and int(v['nb_frames']) > 0 and audio_ok))
        results.append(rec)
        print(f"{m['idx']:02d} http={code} wall={wall}s resp_ms={resp_ms} "
              f"verify={v} ok={rec['ok']}" + (' note=' + note if note else ''))
        with open(HERE + '/results.json', 'w', encoding='utf-8') as fj:
            json.dump(results, fj, ensure_ascii=False, indent=1)

    if args.dry_run:
        print(f"dry-run 計畫共 {len(man)} 鏡")
        return
    walls = [r['wall_s'] for r in results if r['http_code'] == 200]
    summary = dict(shots=len(results), fail_count=sum(1 for r in results if not r['ok']),
                   median_wall_s=median(walls), p95_wall_s=p95(walls),
                   median_resp_ms=median([r['resp_elapsed_ms'] for r in results
                                          if r.get('resp_elapsed_ms') is not None]))
    json.dump(dict(summary=summary, results=results),
              open(HERE + '/results.json', 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)
    print('summary:', json.dumps(summary, ensure_ascii=False))

if __name__ == '__main__':
    main()
