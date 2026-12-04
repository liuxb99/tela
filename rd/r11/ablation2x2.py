# -*- coding: utf-8 -*-
"""2x2 消融：shot01 同 seed，audio{none,forced} x cache{cold,hit}。順序 A,B 冷；C,D 命中。"""
import sys, json, time, pathlib, urllib.request
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
m = json.load(open('D:/AI-Design/tela-native/rd/r11/manifest.json', encoding='utf-8'))[0]
OUT = pathlib.Path('D:/AI-Design/tela-native/rd/r11/ablation')
OUT.mkdir(exist_ok=True)
S = 124  # 與正式 R11 配方同幀數，純化 audio/cache 兩軸
shots = [
    ('A_cold_none',  None),
    ('B_cold_forced', m['guide']),
    ('C_hit_none',   None),
    ('D_hit_forced',  m['guide']),
]
res = []
for tag, guide in shots:
    refs = [m['ref']] + ([guide] if guide else [])
    body = dict(prompt=m['prompt'], refs=refs, size='832x480', frames=S,
                seed=m['seed'], cfg=5.0, audio='forced' if guide else 'none',
                out=(OUT / (tag + '.mp4')).as_posix(),
                request='abl-' + tag)
    t0 = time.time(); rec = dict(tag=tag, audio=body['audio'], refs=len(refs))
    try:
        req = urllib.request.Request('http://127.0.0.1:8765/render',
            data=json.dumps(body, ensure_ascii=False).encode(),
            headers={'Content-Type': 'application/json'}, method='POST')
        with urllib.request.urlopen(req, timeout=900) as r:
            rd = json.loads(r.read().decode('utf-8', 'replace'))
        rec.update(http=200, wall_s=round(time.time()-t0,1),
                   encode_ms=rd.get('encode_ms'), dit_ms=rd.get('dit_ms'),
                   sample_ms=rd.get('sample_ms'), decode_ms=rd.get('decode_ms'),
                   cache_hit=rd.get('cache_hit'))
    except Exception as e:
        note = repr(e)[:150]
        try: note += '|body:' + e.read().decode('utf-8','replace')[:200]
        except Exception: pass
        rec.update(http=None, wall_s=round(time.time()-t0,1), note=note)
    print(json.dumps(rec, ensure_ascii=False), flush=True)
    res.append(rec)
    (OUT/'ablation.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
print('ablation_done', flush=True)
