"""階梯回歸：17→33→65→124 幀（832x480，正式配方尺寸），逐級寫 ladder.jsonl。
前置: sched.py acquire。每級 client timeout 1200s；任一級失敗即停止。"""
import sys, json, time, urllib.request, urllib.error, pathlib, subprocess
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
HERE = pathlib.Path('D:/AI-Design/tela-native/rd')
SCHED = ['python', 'D:/AI-Design/tela-native/rd/gpu_sched/sched.py']
ref = next(pathlib.Path('D:/AI-Design/tela-native/rd/r11/shots').glob('01_*/ref.jpg'))
OUT = HERE / 'logs' / 'ladder.jsonl'

def render(n, timeout=1250):
    req = {"prompt": "古風電影，女子旋轉起舞，中景", "ref": str(ref),
           "size": "832x480", "frames": n, "seed": 42, "cfg": 5.0,
           "audio": "none", "guide": None,
           "out": "D:/AI-Design/tela-native/rd/logs/ladder_%d.mp4" % n,
           "frames_out": n, "request": "ladder-%d-%d" % (n, int(time.time()))}
    body = json.dumps(req).encode()
    r = urllib.request.Request("http://127.0.0.1:8765/render", data=body,
                               headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.time()
    try:
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            raw = resp.read().decode('utf-8', 'replace')
        rec = dict(n=n, ok=True, wall=round(time.time() - t0, 1), resp=json.loads(raw))
    except Exception as e:
        note = repr(e)[:200]
        try:
            note += '|body:' + e.read().decode('utf-8', 'replace')[:300]
        except Exception:
            pass
        rec = dict(n=n, ok=False, wall=round(time.time() - t0, 1), note=note)
    with open(OUT, 'a', encoding='utf-8') as f:
        f.write(json.dumps(rec, ensure_ascii=False) + '\n')
    print('n=%d ok=%s wall=%.1fs' % (n, rec['ok'], rec['wall']), flush=True)
    return rec['ok']

ok_all = True
for n in [17, 33, 33, 65, 124]:
    outp = subprocess.run(SCHED + ['new', 'ladder-%d' % n, '--engine', 'tela', '--frames', str(n)],
                          capture_output=True, text=True).stdout
    tid = int(outp.split('task_id=')[1].split()[0])
    subprocess.run(SCHED + ['acquire', str(tid), '--min-ram', '8'], capture_output=True, text=True)
    ok = render(n)
    subprocess.run(SCHED + ['release', str(tid), '--result', 'ok' if ok else 'fail'],
                   capture_output=True, text=True)
    if not ok:
        ok_all = False
        break
print('ladder_done all_ok=%s' % ok_all, flush=True)
