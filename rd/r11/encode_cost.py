# -*- coding: utf-8 -*-
"""編碼成本研究：prompt 長度 vs encode_ms（短/中 prompt 在已佔 prompt+sheet 快取的 serve 上測跨鏡內容快取）。
   注：prompt 縮短只動 rd/r11 研發副本，正式配方 prompt.txt 不動（保留原始配方）。"""
import sys, json, time, pathlib, urllib.request
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
man = json.load(open('D:/AI-Design/tela-native/rd/r11/manifest.json', encoding='utf-8'))
m0, m1 = man[0], man[1]
OUT = pathlib.Path('D:/AI-Design/tela-native/rd/r11/ablation'); OUT.mkdir(exist_ok=True)
full = m0['prompt']
print('shot01 prompt chars=', len(full), flush=True)
cases = [
    ('E_full80', full, m0),                                        # 80% 長度（與 shot01 同鏡同 seed）
    ('F_shot02_full', m1['prompt'], m1),                           # 鏡02 全 prompt（跨鏡表：驗證跨鏡表不共用→鏡02冷）
]
res = []
for tag, p, m in cases:
    body = dict(prompt=p, refs=[m['ref'], m['guide']], size='832x480', frames=124,
                seed=m['seed'], cfg=5.0, audio='forced',
                out=(OUT / (tag + '.mp4')).as_posix(), request='enc-' + tag)
    t0 = time.time(); rec = dict(tag=tag, chars=len(p))
    try:
        req = urllib.request.Request('http://127.0.0.1:8765/render',
            data=json.dumps(body, ensure_ascii=False).encode(),
            headers={'Content-Type': 'application/json'}, method='POST')
        with urllib.request.urlopen(req, timeout=900) as r:
            rd = json.loads(r.read().decode('utf-8', 'replace'))
        rec.update(http=200, wall_s=round(time.time()-t0,1), encode_ms=round(rd.get('encode_ms') or 0),
                   dit_ms=round(rd.get('dit_ms') or 0), hit=rd.get('cache_hit'))
    except Exception as e:
        note = repr(e)[:150]
        try: note += '|body:' + e.read().decode('utf-8','replace')[:200]
        except Exception: pass
        rec.update(http=None, wall_s=round(time.time()-t0,1), note=note)
    print(json.dumps(rec, ensure_ascii=False), flush=True)
    res.append(rec)
    (OUT/'encode_cost.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
print('enc_cost_done', flush=True)
