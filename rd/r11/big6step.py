# -*- coding: utf-8 -*-
"""指令4：1344x768、124帧、6-step 正式配方测试（shot01/02/09 代表镜），目标单镜 wall<120s。
   基线 = 同配方 8-step（R11 批次 median 212.8s）。记录逐步 step_ms 以量化 6-step 节省。"""
import sys, json, time, pathlib, urllib.request
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
man = json.load(open('D:/AI-Design/tela-native/rd/r11/manifest.json', encoding='utf-8'))
OUT = pathlib.Path('D:/AI-Design/tela-native/rd/r11/big6'); OUT.mkdir(exist_ok=True)
cases = []
for m in man:
    if m['idx'] not in ('01', '02', '09'): continue
    for steps in (8, 6):
        cases.append((m, steps))
res = []
for m, steps in cases:
    body = dict(prompt=m['prompt'], refs=[m['ref'], m['guide']], size='1344x768', frames=124,
                seed=m['seed'], cfg=5.0, audio=m['audio'], steps=steps,
                out=(OUT / f"shot{m['idx']}_{steps}s.mp4").as_posix(),
                request=f"big{steps}-shot{m['idx']}-{int(time.time())}")
    t0 = time.time(); rec = dict(idx=m['idx'], steps=steps)
    try:
        req = urllib.request.Request('http://127.0.0.1:8765/render',
            data=json.dumps(body, ensure_ascii=False).encode(),
            headers={'Content-Type': 'application/json'}, method='POST')
        with urllib.request.urlopen(req, timeout=900) as r:
            rd = json.loads(r.read().decode('utf-8', 'replace'))
        rec.update(http=200, wall_s=round(time.time()-t0,1),
                   encode_ms=round(rd.get('encode_ms') or 0), dit_ms=round(rd.get('dit_ms') or 0),
                   decode_ms=round(rd.get('decode_ms') or 0), hit=rd.get('cache_hit'),
                   w=rd.get('width'), h=rd.get('height'))
    except Exception as e:
        note = repr(e)[:150]
        try: note += '|body:' + e.read().decode('utf-8','replace')[:200]
        except Exception: pass
        rec.update(http=None, wall_s=round(time.time()-t0,1), note=note)
    print(json.dumps(rec, ensure_ascii=False), flush=True)
    res.append(rec)
    (OUT/'big6.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
print('big6_done', flush=True)
