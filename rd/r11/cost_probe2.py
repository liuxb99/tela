# -*- coding: utf-8 -*-
"""编碼成本 discriminating test：same short prompt, no-ref vs with-ref vs same-ref-repeat。
   判别 encode_ms 主成本是 ref 图 VAE/vision 编码还是常驻负载。"""
import sys, json, time, pathlib, urllib.request
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
m = json.load(open('D:/AI-Design/tela-native/rd/r11/manifest.json', encoding='utf-8'))[8]  # shot09 短 prompt
m0 = json.load(open('D:/AI-Design/tela-native/rd/r11/manifest.json', encoding='utf-8'))[0]
OUT = pathlib.Path('D:/AI-Design/tela-native/rd/r11/ablation')
P = 'A girl in red dress dancing among red spider lily fields, cinematic.'
cases = [
    ('G_noref_short',   P,            None),   # 无 ref：encode 底线
    ('H_fullref_short', P,            m0),     # 同短 prompt + shot01 ref+guide
    ('I_fullref_again', P,            m0),     # 同内容重发：内容缓存命中成本
]
res = []
for tag, p, src in cases:
    refs = [src['ref'], src['guide']] if src else []
    body = dict(prompt=p, refs=refs, size='832x480', frames=124, seed=42, cfg=5.0,
                audio='forced' if src else 'none',
                out=(OUT / (tag + '.mp4')).as_posix(), request='cost-' + tag)
    t0 = time.time(); rec = dict(tag=tag, chars=len(p))
    try:
        req = urllib.request.Request('http://127.0.0.1:8765/render',
            data=json.dumps(body, ensure_ascii=False).encode(),
            headers={'Content-Type': 'application/json'}, method='POST')
        with urllib.request.urlopen(req, timeout=900) as r:
            rd = json.loads(r.read().decode('utf-8', 'replace'))
        rec.update(http=200, wall_s=round(time.time()-t0,1), encode_ms=round(rd.get('encode_ms') or 0),
                   dit_ms=round(rd.get('dit_ms') or 0), decode_ms=round(rd.get('decode_ms') or 0), hit=rd.get('cache_hit'))
    except Exception as e:
        note = repr(e)[:150]
        try: note += '|body:' + e.read().decode('utf-8','replace')[:200]
        except Exception: pass
        rec.update(http=None, wall_s=round(time.time()-t0,1), note=note)
    print(json.dumps(rec, ensure_ascii=False), flush=True)
    res.append(rec)
    (OUT/'cost2.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
print('cost2_done', flush=True)
