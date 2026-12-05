# -*- coding: utf-8 -*-
"""r14_window_batch.py -- build new dance windows from the ORIGINAL dance MV and run the frozen
tela recipe on each one.

Pipeline per window (t seconds on the original timeline):
  1. cut   : ffmpeg -ss t -> 124 frames @24fps, 1280x720, with audio  (windows/<w>/clip.mp4 + .wav)
  2. mocap : gvhmr.exe demo clip.mp4 (GPU)
  3. json  : smplx_to_json.py hmr4d_results.pt -> motion.json (24fps, frames = clip frames)
  4. guide : blender r14_mannequin_guide.py --motion motion.json -> 1344x768 mannequin guide mp4
  5. tela  : POST /render frozen recipe (int8_convrot + pika flex6 + spark, 6 steps, cfg 1.0,
             1344x768, 124 frames, refs=[sheet, guide.mp4, window.wav], audio=forced)

GPU: one shared lock (rd/gpu_sched/sched.py) is held for the whole batch, heartbeat every 60 s.
Resumable: per-window stage flags live in rd/r14/windows_<tag>.json.

Usage:
  python r14_window_batch.py --times 192.4,197.6,202.8 --tag w03
  python r14_window_batch.py --times 192.4 --tag w03 --from-stage guide      # resume
  python r14_window_batch.py --times 0,5.17 --tag t --dry-run
"""
import sys, json, pathlib, subprocess, threading, time, urllib.request, urllib.error

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

RD = pathlib.Path('D:/AI-Design/tela-native/rd')
SERVE = 'http://127.0.0.1:8765'
GVHMR = 'D:/AI-Design/mocap/env/Scripts/gvhmr.exe'
GVHMR_CWD = 'D:/AI-Design/mocap'
PY = 'D:/AI-Design/mocap/env/Scripts/python.exe'
BLENDER = r'C:\Program Files\Blender Foundation\Blender 5.2\blender.exe'
SRC = pathlib.Path('D:/AI-Design/mp4/oda/repro-spider-20261119/source.mp4')
SHEET = str(RD / 'r11/shots/01_job-1795756465806436/ref.jpg')
# COSTUME ANCHOR: a frame from our own successful w04 render (red floor-length phoenix gown, phoenix
# crown, red sheer veils). The original sheet is a bra-top set and the engine follows it, which is why
# w302/w303 drifted to two-piece/bare-midriff costumes. A second IMAGE ref (the engine allows one
# video only, images are unlimited) pins the gown structure.
ANCHOR = RD / 'r14/refs/costume_anchor_01.png'
MOCAP = RD / 'mocap'

# LOCKED costume prompt: the character sheet is a red/gold bra-top + tiny bottoms, which drifts between
# shots; we instead lock an elegant red-gold floor-length dance robe (same face/crown/red-gold palette).
PROMPT = ('一位古风妖姬在古色古香的宫殿厅堂中独自起舞。角色服装（必须全程严格一致）：一袭朱红底金凤凰刺绣的'
          '【连身及地长裙】，抹胸交领上襦与长裙连为一体，腰部由金凤纹腰链与红色织金腰封完整包覆，绝无露腰；'
          '裙摆及地遮住双腿，广袖长舒，红色薄纱长飘带绕臂翻飞；头戴金色凤凰发冠与红宝石额饰，乌黑长发盘髻，'
          '赤金刺绣与金丝流苏，雍容妖娆。动作与参考骨架逐帧一致，布料随动作自然摆动，全身入镜，'
          '固定机位中景，烛光暖调电影感，高清写实质感。'
          '服装在每一帧严格一致：连身长裙、红色与金色、腰腹被衣料覆盖，不可出现两件式、短上衣、露腰肚兜或比基尼。')
PROMPT_NEG = ('比基尼,泳装,裸露,短裙,露腰,两件式,短上衣,肚兜,脐,腰腹裸露,分体式服装,变形肢体,'
             '多余手臂,多余手指,扭曲脸,文字,水印,字幕')

args = sys.argv[1:]


def av(flag, default=None):
    return args[args.index(flag) + 1] if flag in args else default


TIMES = [float(x) for x in av('--times', '').split(',') if x.strip()]
TAG = av('--tag', 'w')
START_IDX = int(av('--start-idx', '101'))
FRAMES = int(av('--frames', '124'))
FPS = 24
SIZE = av('--size', '1344x768')
W, H = [int(v) for v in SIZE.split('x')]
CLIP_SEC = FRAMES / FPS
OUTROOT = RD / av('--out-dir', 'r14/windows') / TAG
UNTIL = av('--until-stage', 'tela')
FROM = av('--from-stage', 'cut')
DRY = '--dry-run' in args
STATE_PATH = RD / 'r14' / f'windows_{TAG}.json'
OUTROOT.mkdir(parents=True, exist_ok=True)
LOG = open(RD / 'r14' / f'windows_{TAG}.log', 'a', encoding='utf-8')

STAGES = ['cut', 'mocap', 'json', 'guide', 'tela']


def log(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + '\n')
    LOG.flush()


def sh(cmd, cwd=None, timeout=3600):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError('cmd failed rc=%d: %s\n%s\n%s' % (
            r.returncode, ' '.join(str(c) for c in cmd), (r.stdout or '')[-1500:], (r.stderr or '')[-1500:]))
    return r


def probe(p):
    r = subprocess.run(['ffprobe', '-v', 'error', '-show_entries',
                        'stream=codec_type,width,height,nb_frames,r_frame_rate:format=duration',
                        '-of', 'json', str(p)], capture_output=True, text=True)
    d = json.loads(r.stdout or '{}')
    v = next((s for s in d.get('streams', []) if s.get('codec_type') == 'video'), {})
    has_a = any(s.get('codec_type') == 'audio' for s in d.get('streams', []))
    return {'w': v.get('width'), 'h': v.get('height'), 'frames': v.get('nb_frames'),
            'dur': round(float(d.get('format', {}).get('duration', 0) or 0), 3), 'has_audio': has_a}


def post(path, payload=None, timeout=3600):
    data = None if payload is None else json.dumps(payload).encode('utf-8')
    req = urllib.request.Request(SERVE + path, data=data,
                                 headers={'Content-Type': 'application/json'}, method='POST' if data else 'GET')
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode('utf-8', 'replace')


def sched(*a):
    if '--no-lock' in args:   # 外部協調模式：不動 gpu_lock，只記錄
        return 0, 'lock=0'
    cmd = [PY, str(RD / 'gpu_sched/sched.py')] + [str(x) for x in a]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace')
    return r.returncode, (r.stdout + r.stderr)


# ---------------------------------------------------------------- stages
def stage_cut(w):
    d = OUTROOT / w['name']
    d.mkdir(parents=True, exist_ok=True)
    clip = d / 'clip.mp4'
    if clip.exists() and probe(clip)['frames'] == str(FRAMES):
        return clip
    sh(['ffmpeg', '-y', '-v', 'error', '-ss', f"{w['t']:.3f}", '-i', str(SRC),
        '-t', f'{CLIP_SEC:.4f}', '-vf', f'fps={FPS},scale=1280:720', '-frames:v', str(FRAMES),
        '-c:v', 'libx264', '-crf', '17', '-pix_fmt', 'yuv420p',
        '-c:a', 'aac', '-b:a', '192k', '-ar', '44100', str(clip)])
    p = probe(clip)
    if p['frames'] != str(FRAMES):
        raise RuntimeError(f'cut produced {p["frames"]} frames, want {FRAMES}')
    return clip


def stage_mocap(w, clip):
    d = OUTROOT / w['name'] / 'gvhmr'
    d.mkdir(parents=True, exist_ok=True)
    pt = next(iter(d.rglob('hmr4d_results.pt')), None)
    if pt:
        return pt
    t0 = time.time()
    r = subprocess.run([GVHMR, 'demo', str(clip), '-o', str(d)], cwd=GVHMR_CWD,
                       capture_output=True, text=True, timeout=5400)
    w['mocap_s'] = round(time.time() - t0, 1)
    if r.returncode != 0:
        (d / 'fail.log').write_text((r.stdout or '') + '\n' + (r.stderr or ''), encoding='utf-8')
        raise RuntimeError('gvhmr rc=%d (see fail.log)' % r.returncode)
    pt = next(iter(d.rglob('hmr4d_results.pt')), None)
    if not pt:
        raise RuntimeError('gvhmr produced no hmr4d_results.pt')
    return pt


def stage_json(w, clip, pt):
    motion = OUTROOT / w['name'] / 'motion.json'
    sh([PY, str(MOCAP / 'smplx_to_json.py'), str(pt), str(motion),
        '--source', str(clip), '--fps', str(FPS)], cwd=str(MOCAP))
    mj = json.loads(motion.read_text(encoding='utf-8'))
    w['motion_frames'] = mj['frames']
    if int(mj['frames']) != FRAMES:
        log(f"  WARN motion frames {mj['frames']} != {FRAMES}")
    try:
        out = sh([PY, str(MOCAP / 'r14_mocap_clean.py'), str(OUTROOT / w['name'])], cwd=str(MOCAP)).stdout
        log('  ' + (out.strip().splitlines()[-1] if out.strip() else 'clean: no output'))
    except Exception as e:
        log('  WARN mocap clean failed:', str(e)[:200])
    return motion


def stage_guide(w, motion):
    rel = (OUTROOT / w['name']).relative_to(RD).as_posix()
    r = sh([BLENDER, '-b', '-P', str(MOCAP / 'r14_mannequin_guide.py'), '--',
            '--shot', str(w['idx']), '--motion', str(motion), '--res', SIZE,
            '--out', rel, '--tag', TAG], timeout=1800)
    guide = OUTROOT / w['name'] / f'guide_shot{w["idx"]:02d}_{TAG}.mp4'
    if not guide.exists():
        tail = '\n'.join((r.stdout or '').splitlines()[-25:])
        raise RuntimeError('guide missing after blender run:\n' + tail)
    p = probe(guide)
    w['guide_probe'] = p
    if p['frames'] != str(FRAMES):
        raise RuntimeError(f'guide frames {p["frames"]} != {FRAMES}')
    return guide


def stage_tela(w, guide, clip):
    out = OUTROOT / w['name'] / f'tela_{w["name"]}_{TAG}.mp4'
    if out.exists() and probe(out)['frames'] == str(FRAMES):
        w['tela_probe'] = probe(out)
        return out
    wav = OUTROOT / w['name'] / 'window.wav'
    if not wav.exists():
        sh(['ffmpeg', '-y', '-v', 'error', '-i', str(clip), '-vn', '-ac', '2', '-ar', '32000', str(wav)])
    payload = {'prompt': PROMPT, 'prompt_neg': PROMPT_NEG, 'out': str(out), 'seed': 700000000000000 + w['idx'],
               'cfg': 1.0, 'steps': 6, 'frames': FRAMES, 'width': W, 'height': H,
               'refs': ([SHEET, str(ANCHOR)] if ANCHOR.exists() else [SHEET]) + [str(guide), str(wav)],
               'audio': 'forced'}
    t0 = time.time()
    resp = post('/render', payload)
    w['tela_s'] = round(time.time() - t0, 1)
    w['tela_resp'] = resp[:400]
    p = probe(out)
    w['tela_probe'] = p
    if p['frames'] != str(FRAMES) or (p['w'], p['h']) != (W, H):
        raise RuntimeError(f'tela output geometry {p} != {W}x{H}/{FRAMES}f')
    return out


# ---------------------------------------------------------------- main
def main():
    if not TIMES:
        raise SystemExit('--times required')
    state = {'tag': TAG, 'src': str(SRC), 'frames': FRAMES, 'size': SIZE, 'windows': []}
    if STATE_PATH.exists():
        state = json.loads(STATE_PATH.read_text(encoding='utf-8'))
    done_names = {x['name']: x for x in state['windows']}
    for i, t in enumerate(TIMES):
        name = f'w{START_IDX + i:03d}'
        w = done_names.get(name) or {'name': name, 'idx': START_IDX + i, 't': round(t, 6),
                                     'stages': {}, 'errors': []}
        if name not in done_names:
            state['windows'].append(w)
        done_names[name] = w
    start_i = STAGES.index(FROM) if FROM in STAGES else 0
    until_i = STAGES.index(UNTIL) if UNTIL in STAGES else len(STAGES) - 1

    if DRY:
        for w in state['windows']:
            d = OUTROOT / w['name']
            log('DRY', w['name'], 't=', w['t'], 'dir', d,
                'clip', (d / 'clip.mp4').exists(), 'motion', (d / 'motion.json').exists(),
                'guide', (d / f'guide_shot{w["idx"]:02d}_{TAG}.mp4').exists(),
                'tela', (d / f'tela_{w["name"]}_{TAG}.mp4').exists())
        return

    lock_id = None
    stop = threading.Event()

    def hb():
        while not stop.wait(60):
            try:
                sched('heartbeat', lock_id)
            except Exception:
                pass

    try:
        rc, outtxt = sched('new', f'r14win_{TAG}', '--engine', 'tela')
        lock_id = int(outtxt.split('=')[1].strip())
        rc, outtxt = sched('acquire', lock_id, '--steal')
        log('[sched] acquire', lock_id, 'rc', rc, outtxt.strip())
        if rc != 0:
            raise RuntimeError('GPU lock acquire failed: ' + outtxt[:300])
        threading.Thread(target=hb, daemon=True).start()

        for w in state['windows']:
            stages = w['stages']
            try:
                clip = OUTROOT / w['name'] / 'clip.mp4'
                if start_i <= 0 and 'cut' not in stages:
                    clip = stage_cut(w)
                    stages['cut'] = probe(clip)
                    log(w['name'], 'cut', stages['cut'])
                pt = None
                if start_i <= 1 and 'mocap' not in stages:
                    pt = stage_mocap(w, clip)
                    stages['mocap'] = {'pt': str(pt), 'wall_s': w.get('mocap_s')}
                    log(w['name'], 'mocap', stages['mocap'])
                motion = OUTROOT / w['name'] / 'motion.json'
                if start_i <= 2 and 'json' not in stages:
                    motion = stage_json(w, clip, pt or next(iter((OUTROOT / w['name'] / 'gvhmr').rglob('hmr4d_results.pt'))))
                    stages['json'] = {'frames': w.get('motion_frames')}
                    log(w['name'], 'json', stages['json'])
                guide = OUTROOT / w['name'] / f'guide_shot{w["idx"]:02d}_{TAG}.mp4'
                if start_i <= 3 and 'guide' not in stages:
                    guide = stage_guide(w, motion)
                    stages['guide'] = w.get('guide_probe')
                    log(w['name'], 'guide', stages['guide'])
                if until_i >= 4 and start_i <= 4 and 'tela' not in stages:
                    out = stage_tela(w, guide, clip)
                    stages['tela'] = w.get('tela_probe')
                    log(w['name'], 'tela', stages['tela'], 'wall', w.get('tela_s'), 's')
            except Exception as e:
                w['errors'].append(repr(e)[:600])
                log(w['name'], 'ERROR', repr(e)[:600])
                STATE_PATH.write_text(json.dumps(state, indent=1, ensure_ascii=False), encoding='utf-8')
                raise
            STATE_PATH.write_text(json.dumps(state, indent=1, ensure_ascii=False), encoding='utf-8')
    finally:
        stop.set()
        if lock_id:
            ok = all((UNTIL if UNTIL in STAGES else 'tela') in w['stages'] for w in state['windows'])
            sched('release', lock_id, '--result', 'ok' if ok else 'fail', '--note', f'r14 windows {TAG}')
        STATE_PATH.write_text(json.dumps(state, indent=1, ensure_ascii=False), encoding='utf-8')
    log('WINDOW_BATCH_DONE', TAG, [w['name'] for w in state['windows']])


if __name__ == '__main__':
    main()
