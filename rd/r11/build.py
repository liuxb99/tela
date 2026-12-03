# -*- coding: utf-8 -*-
"""R11 驗收資料集 build：從 gufeng.json 候選池選 10 鏡並建檔。"""
import sys, json, os, re, shutil, subprocess
try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

POOL = r"C:/Users/cyliu99/AppData/Local/hermes/cache/scratch/gufeng.json"
OUT  = r"D:/AI-Design/tela-native/rd/r11"
CH   = r"D:/AI-Design/mp4/oda/characters"
NAME_RE = re.compile(r'(南宫婉|褒姒|小白|白華|白华|妲己|杨贵妃|貂蝉|西施|嫦娥|女娲)')

def norm(p): return str(p).replace('\\', '/')

def clean_prompt(pr):
    return re.split(r'（nonce', str(pr))[0].strip()

def signature(cp):
    """傳回角色特徵 key（優先中文角色名）。"""
    m = NAME_RE.search(cp)
    if m:
        return m.group(1)
    if '空镜' in cp[:24]:
        return '空镜'
    ap = re.search(r'主角[:：]\s*(.*)', cp, re.S)
    return ('APP:' + ap.group(1)[:40]) if ap else ('APP:' + cp[:30])

def ffprobe_json(path):
    r = subprocess.run(
        ['ffprobe', '-v', 'error', '-print_format', 'json',
         '-show_streams', '-show_format', norm(path)],
        capture_output=True)
    return json.loads(r.stdout.decode('utf-8', 'replace') or '{}')

def main():
    data = json.load(open(POOL, encoding='utf-8'))
    rows = []
    for d in data:
        mp4, metap = norm(d['mp4']), norm(d['meta'])
        seed = d['seed']; W = str(d['w']); H = str(d['h']); FR = str(d['frames'])
        meta = None
        try:
            meta = json.load(open(metap, encoding='utf-8'))
            seed = meta.get('seed', seed)
            W = str(meta.get('width', W)); H = str(meta.get('height', H))
            FR = str(meta.get('frames', FR))
            cp = clean_prompt(meta.get('prompt', d['prompt']))
        except Exception:
            cp = clean_prompt(d['prompt'])
        rows.append(dict(job_id=d['job_id'], mp4=mp4, seed=seed, w=W, h=H,
                         frames=int(FR), sig=signature(cp), prompt=cp,
                         fps=str(d.get('fps', '24'))))

    os.makedirs(OUT + '/shots', exist_ok=True)
    if os.path.isdir(OUT + '/shots'):
        shutil.rmtree(OUT + '/shots')
    os.makedirs(OUT + '/shots', exist_ok=True)

    # 每特徵取最优：優先完整可渲鏡（frames<=124）、再 1344x768、再 frames 高
    best = {}
    for r in rows:
        rank = (1 if r['frames'] <= 124 else 0,
                1 if (r['w'], r['h']) == ('1344', '768') else 0,
                r['frames'], r['job_id'])
        cur = best.get(r['sig'])
        if cur is None or rank > cur[0]:
            best[r['sig']] = (rank, r)

    order_forced = ['褒姒', '南宫婉', '小白', '白華',
                    'APP:tall slender fox-sorceress dancer, 168 c',
                    'APP:long black hair in high bun, delicate si',
                    'APP:young slender woman 168 cm, long black h',
                    'APP:夕月']
    order_none = ['空镜', 'APP:古风电影 MV 镜头，5 秒。银发舞姬于青铜巨池前高速旋转胡']

    picks = []
    for i, key in enumerate(order_forced):
        cands = [r for sig, (_, r) in best.items() if sig.startswith(key[:20])]
        assert cands, f'無候選: {key}'
        picks.append((i, cands[0], 'forced'))
    for i, key in enumerate(order_none):
        cands = [r for sig, (_, r) in best.items() if sig.startswith(key[:20])]
        assert cands, f'無候選: {key}'
        picks.append((len(order_forced) + i, cands[0], 'none'))

    ref_map = {
        '褒姒': CH + '/baosi/baosi_sheet_v1.jpg',
        'APP:tall slender fox-sorceress dancer, 168 c': CH + '/jiuwei_meihuo_v1.jpg',
    }

    os.makedirs(OUT + '/shots', exist_ok=True)
    manifest = []
    for idx, r, audio in picks:
        jdir = norm(OUT) + f'/shots/{idx+1:02d}_' + r['job_id'][:20]
        os.makedirs(jdir, exist_ok=True)
        # source.mp4
        shutil.copy2(r['mp4'], jdir + '/source.mp4')
        # prompt.txt（已剝 nonce）
        open(jdir + '/prompt.txt', 'w', encoding='utf-8').write(r['prompt'])
        # ref.jpg
        ref_src = ref_map.get(r['sig'])
        if ref_src is None:
            for sigk, v in ref_map.items():
                if r['sig'].startswith(sigk[:20]):
                    ref_src = v
                    break
        if ref_src and os.path.isfile(ref_src):
            shutil.copy2(ref_src, jdir + '/ref.jpg')
            ref_source = 'characters:' + ref_src[len(norm(CH)) + 1:]
        else:
            subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', r['mp4'],
                            '-frames:v', '1', jdir + '/ref.jpg'], capture_output=True)
            ref_source = 'output_first_frame'
        # guide.wav（僅 forced；原採樣率 PCM）
        guide = None
        if audio == 'forced':
            guide = jdir + '/guide.wav'
            p = subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', r['mp4'],
                                '-vn', '-map', '0:a:0', '-c:a', 'pcm_s16le', guide],
                               capture_output=True)
            if p.returncode != 0 or not os.path.isfile(guide):
                raise RuntimeError('guide.wav 失敗 ' + r['job_id'] + ' ' + p.stderr.decode('utf-8', 'replace')[:200])
        # shot.json
        shot = dict(idx=idx + 1, job_id=r['job_id'], prompt=r['prompt'], seed=r['seed'], sig=r['sig'],
                    orig_w=int(r['w']), orig_h=int(r['h']), orig_nb_frames=r['frames'],
                    fps=r['fps'], audio=audio, ref_source=ref_source,
                    source_mp4=r['mp4'], dir=jdir)
        json.dump(shot, open(jdir + '/shot.json', 'w', encoding='utf-8'),
                  ensure_ascii=False, indent=1)
        m = dict(shot)
        m['ref'] = jdir + '/ref.jpg'
        m['guide'] = guide
        m['out'] = jdir + '/out_r11.mp4'
        manifest.append(m)

    json.dump(manifest, open(OUT + '/manifest.json', 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)

    # ===== 驗證 =====
    man = json.load(open(OUT + '/manifest.json', encoding='utf-8'))
    print('manifest entries:', len(man))
    assert len(man) == 10
    sigs = set(); ok = True
    for m in man:
        files = ['prompt.txt', 'ref.jpg', 'shot.json', 'source.mp4']
        if m['audio'] == 'forced':
            files.append('guide.wav')
        miss = [f for f in files if not os.path.isfile(m['dir'] + '/' + f)]
        pj = ffprobe_json(m['dir'] + '/source.mp4')
        vst = next((s for s in pj.get('streams', []) if s.get('codec_type') == 'video'), {})
        ast = next((s for s in pj.get('streams', []) if s.get('codec_type') == 'audio'), {})
        print(f"{m['idx']:02d} {m['job_id'][:24]} {m['orig_w']}x{m['orig_h']}x{m['orig_nb_frames']} "
              f"audio={m['audio']} ref={m['ref_source']} sig={m['sig'][:26]} "
              f"ffprobe_src={vst.get('width')}x{vst.get('height')} audio_stream={'Y' if ast else 'N'}"
              + (' MISS:' + ','.join(miss) if miss else ''))
        if miss: ok = False
        sigs.add(m['sig'])
    forced_sigs = {m['sig'] for m in man if m['audio'] == 'forced'}
    print('forced 特徵數:', len(forced_sigs), '(需>=6)')
    print('有 1344x768:', any(m['orig_w'] == 1344 for m in man))
    print('ALL OK' if ok and len(forced_sigs) >= 6 else 'PROBLEM')

if __name__ == '__main__':
    main()
