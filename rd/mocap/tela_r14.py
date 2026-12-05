# -*- coding: utf-8 -*-
"""R14 tela render client: frozen recipe (int8_convrot + pika flex6 lora + spark, 6-step, cfg 1.0,
1344x768, 124 frames, REF2VA refs=[character sheet, mannequin guide mp4, guide.wav]).

Differences vs r13/tela_batch3.py:
 - guide comes from the r14 mannequin renderer (r14/guide_shotNN_v1.mp4), not the broken r13 one;
 - geometry is the frozen recipe 1344x768 (manifest carries the old 832x480 production size);
 - the prompt is rewritten as a non-explicit, clothed classical dance prompt (the r11 manifest
   prompts describe explicit nudity; this pipeline must not generate that);
 - takes --shots, --frames, --size, --out-dir, --tag, --prompt-file, --dry-run.

Usage: python tela_r14.py --shots 7 [--size 1344x768] [--tag r02]
"""
import sys, json, pathlib, subprocess, threading, time, urllib.request, urllib.error

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
RD = pathlib.Path('D:/AI-Design/tela-native/rd')
SERVE = 'http://127.0.0.1:8765'
PY = 'D:/AI-Design/mocap/env/Scripts/python.exe'
SHEET = str(RD / 'r11/shots/01_job-1795756465806436/ref.jpg')

args = sys.argv[1:]


def av(flag, default=None):
    return args[args.index(flag) + 1] if flag in args else default


SHOTS = [int(x) for x in av('--shots', '7').split(',')]
SIZE = av('--size', '1344x768')
W, H = [int(v) for v in SIZE.split('x')]
OUT = RD / av('--out-dir', 'r14')
TAG = av('--tag', 'r02')
GUIDE_TAG = av('--guide-tag', 'v1')
PROMPT_FILE = av('--prompt-file', None)
DRY = '--dry-run' in args
OUT.mkdir(parents=True, exist_ok=True)
LOG = open(OUT / f'tela_{TAG}.log', 'a', encoding='utf-8')


def log(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + '\n')
    LOG.flush()


man = json.load(open(RD / 'r11/manifest.json', encoding='utf-8'))
M = {int(x['idx']): x for x in man}

DEFAULT_PROMPT = ('一位身着红色金纹长裙的古风女子，头戴金凤冠，长发垂落，在古色古香的厅堂中起舞。'
                  '全身入镜，动作与参考骨架逐帧一致，布料随动作自然摆动，镜头稳定，柔和光影，'
                  '高清细节，写实电影质感。')


def prompt_for(idx):
    if PROMPT_FILE:
        return pathlib.Path(PROMPT_FILE).read_text(encoding='utf-8')
    return DEFAULT_PROMPT


def post(path, payload=None, timeout=1800):
    req = urllib.request.Request(SERVE + path,
                                 data=None if payload is None else json.dumps(payload).encode('utf-8'),
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode('utf-8', 'replace')


def sched(*a):
    r = subprocess.run([PY, str(RD / 'gpu_sched/sched.py')] + [str(x) for x in a],
                       capture_output=True, text=True, encoding='utf-8', errors='replace')
    log('[sched]', ' '.join(map(str, a)), 'rc', r.returncode, (r.stdout + r.stderr).strip()[:300])
    return r.returncode, (r.stdout or '').strip()


def probe(p):
    r = subprocess.run(['ffprobe', '-v', 'error', '-show_entries',
                        'stream=codec_type,width,height,nb_frames:format=duration', '-of', 'json', str(p)],
                       capture_output=True, text=True, encoding='utf-8', errors='replace')
    try:
        d = json.loads(r.stdout)
    except Exception:
        return {'error': r.stdout[:200] + r.stderr[:200]}
    v = next((s for s in d.get('streams', []) if s.get('codec_type') == 'video'), {})
    a = next((s for s in d.get('streams', []) if s.get('codec_type') == 'audio'), None)
    return {'w': v.get('width'), 'h': v.get('height'), 'frames': v.get('nb_frames'),
            'dur': round(float(d.get('format', {}).get('duration', 0)), 3), 'has_audio': a is not None}


results = OUT / f'tela_{TAG}_results.json'
R = json.load(open(results, encoding='utf-8')) if results.exists() else {}
lock_id, stop_hb = None, threading.Event()


def hb():
    while not stop_hb.wait(120):
        try:
            if lock_id:
                sched('heartbeat', lock_id)
        except Exception as e:
            log('hb err', repr(e)[:100])


try:
    if DRY:
        for idx in SHOTS:
            m = M[idx]
            g = OUT / f'guide_shot{idx:02d}_{GUIDE_TAG}.mp4'
            log('DRY shot', idx, 'guide', g.exists(), probe(g) if g.exists() else '(missing)',
                'seed', m['seed'], 'frames', m['orig_nb_frames'])
        raise SystemExit(0)

    rc, out = sched('new', f'r14_tela_{TAG}', '--engine', 'tela')
    lock_id = int(out.split('=')[1].strip())
    rc, out = sched('acquire', lock_id, '--steal')
    if rc != 0:
        raise RuntimeError('GPU lock acquire failed: ' + out[:200])
    threading.Thread(target=hb, daemon=True).start()

    for idx in SHOTS:
        key = str(idx)
        if R.get(key, {}).get('status') == 'ok':
            log('skip already ok', idx)
            continue
        m = M[idx]
        guide = OUT / f'guide_shot{idx:02d}_{GUIDE_TAG}.mp4'
        # per-shot guide.wav (audio RefKind; only ONE video ref allowed). Some r11 dirs lack it -> borrow 07's.
        audio_src = None
        for _cand in [m.get('guide') or '', str(RD / 'r11/shots/07_job-1795135861169233/guide.wav'), str(RD / 'r11/shots/03_job-1795761321166265/guide.wav')]:
            if _cand and pathlib.Path(_cand).exists():
                audio_src = pathlib.Path(_cand); break
        target = OUT / f'tela_shot{idx:02d}_{TAG}.mp4'
        pf = OUT / f'prompt_shot{idx:02d}_{TAG}.txt'
        pf.write_text(prompt_for(idx), encoding='utf-8')
        T = int(m['orig_nb_frames'])
        dur = T / 24.0
        entry = {'guide': str(guide), 'out': str(target), 'size': SIZE, 'frames': T,
                 'started': time.strftime('%H:%M:%S')}
        try:
            if not guide.exists():
                raise FileNotFoundError(str(guide))
            if audio_src is None: raise FileNotFoundError('no guide.wav available')
            # audio goes in as the .wav ref itself; wrapping it in an mp4 makes a 2nd video ref -> HTTP 400
            h = json.loads(post('/health'))
            log('shot', idx, 'pre', {k: h.get(k) for k in ('ready', 'renders', 'vram_free_mb')})
            payload = {'prompt': pf.read_text(encoding='utf-8'), 'out': str(target),
                       'seed': int(m['seed']) or (700000000000000 + idx), 'cfg': 1.0, 'steps': 6, 'frames': T,
                       'width': W, 'height': H,
                       'refs': [SHEET, str(guide)] + ([str(audio_src)] if audio_src else []), 'audio': 'forced'}
            t0 = time.time()
            resp = post('/render', payload)
            wall = round(time.time() - t0, 1)
            entry.update({'status': 'ok', 'wall_s': wall, 'resp': resp[:600],
                          'probe': probe(target) if target.exists() else '(no file)'})
        except urllib.error.HTTPError as e:
            entry.update({'status': 'http_error', 'code': e.code,
                          'body': e.read().decode('utf-8', 'replace')[:400]})
        except Exception as e:
            entry.update({'status': 'error', 'err': repr(e)[:400]})
        entry['done'] = time.strftime('%H:%M:%S')
        R[key] = entry
        json.dump(R, open(results, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
        log('shot', idx, json.dumps(entry, ensure_ascii=False)[:700])
finally:
    stop_hb.set()
    if lock_id:
        ok = all(v.get('status') == 'ok' for k, v in R.items() if k in [str(s) for s in SHOTS])
        try:
            sched('release', int(lock_id), '--result', 'ok' if ok else 'fail', '--note', f'r14 {TAG}')
        except Exception as e:
            log('release err', repr(e)[:150])
    LOG.close()
