"""單一 GPU 調度器：SQLite 任務狀態 + GPU 獨占鎖 + RAM/VRAM 閘門 + 失敗恢復。
用法:
  python sched.py new <name> --engine E [--frames N]    建任務(queued)
  python sched.py acquire <task_id> [--min-vram GB] [--min-ram GB] [--steal]
  python sched.py heartbeat <task_id>
  python sched.py release <task_id> [--result ok|fail] [--note TEXT]
  python sched.py list
  python sched.py status                               鎖與資源快照
"""
import sys, os, sqlite3, time, argparse, subprocess, ctypes
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
DB = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'gpu.db')
STALE_S = 1800  # 心跳逾此秒數的 running 視為殭屍，可 --steal

def conn():
    c = sqlite3.connect(DB, timeout=10)
    c.execute('PRAGMA journal_mode=WAL')
    return c

def init(c):
    c.executescript('''
    CREATE TABLE IF NOT EXISTS tasks(
      id INTEGER PRIMARY KEY, name TEXT, engine TEXT, frames INTEGER,
      state TEXT CHECK(state IN('queued','running','done','fail')),
      created REAL, started REAL, finished REAL, note TEXT);
    CREATE TABLE IF NOT EXISTS gpu_lock(
      id INTEGER PRIMARY KEY CHECK(id=1), task_id INTEGER,
      acquired REAL, heartbeat REAL);
    ''')
    c.commit()

def free_vram_gb():
    try:
        o = subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
                           capture_output=True, text=True, timeout=15)
        return min(int(x) for x in o.stdout.split() if x.isdigit()) / 1024
    except Exception:
        return -1.0

def free_ram_gb():
    class M(ctypes.Structure):
        _fields_ = [('dwLength', ctypes.c_uint32), ('dwMemoryLoad', ctypes.c_uint32),
                    ('ullTotalPhys', ctypes.c_uint64), ('ullAvailPhys', ctypes.c_uint64),
                    ('ullAvailPageFile', ctypes.c_uint64), ('ullTotalPageFile', ctypes.c_uint64),
                    ('ullTotalVirtual', ctypes.c_uint64), ('ullAvailVirtual', ctypes.c_uint64),
                    ('ullAvailExtendedVirtual', ctypes.c_uint64)]
    m = M(ctypes.sizeof(M))
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPhys / 2**30

def holder(c):
    r = c.execute('SELECT task_id, heartbeat FROM gpu_lock WHERE id=1').fetchone()
    return r

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['new','acquire','heartbeat','release','list','status'])
    ap.add_argument('arg', nargs='?', default=None)
    ap.add_argument('--frames', type=int, default=0)
    ap.add_argument('--engine', default='gpu')
    ap.add_argument('--min-vram', type=float, default=0.0)
    ap.add_argument('--min-ram', type=float, default=0.0)
    ap.add_argument('--steal', action='store_true')
    ap.add_argument('--result', default='ok', choices=['ok','fail'])
    ap.add_argument('--note', default='')
    a = ap.parse_args()
    c = conn(); init(c); now = time.time()

    if a.cmd == 'new':
        cur = c.execute('INSERT INTO tasks(name,engine,frames,state,created) VALUES(?,?,?,?,?)',
                        (a.arg, a.engine, a.frames, 'queued', now))
        c.commit(); print('task_id=', cur.lastrowid); return
    if a.cmd == 'list':
        for r in c.execute('SELECT id,name,engine,frames,state,note FROM tasks ORDER BY id'):
            print(r); return
    if a.cmd == 'status':
        print('vram_free_gb=%.2f ram_free_gb=%.2f' % (free_vram_gb(), free_ram_gb()))
        h = holder(c)
        if h and h[1]:
            age = now - h[1]
            print('lock held by task', h[0], 'age_s=%.0f' % age, 'STALE' if age > STALE_S else '')
        else:
            print('lock free')
        return
    tid = int(a.arg)
    if a.cmd == 'heartbeat':
        n = c.execute('UPDATE gpu_lock SET heartbeat=? WHERE id=1 AND task_id=?', (now, tid)).rowcount
        c.commit(); print('hb_updated=', n); return
    if a.cmd == 'acquire':
        h = holder(c)
        if h and h[0] != tid:
            age = now - (h[1] or h[0] if h[1] else h[0])
            age = now - (h[1] or 0)
            stale = age > STALE_S
            if not a.steal or not stale:
                print('DENIED: lock held by task %d (heartbeat age %.0fs%s)' % (h[0], age, ', stale—use --steal' if stale else ''))
                sys.exit(2)
            c.execute('UPDATE tasks SET state="fail", finished=?, note=COALESCE(note,"")||"?stale-steal" WHERE id=?', (now, h[0]))
            print('stole stale lock from task', h[0])
        v, m = free_vram_gb(), free_ram_gb()
        if v >= 0 and v < a.min_vram:
            print('GATE: vram_free %.2fGB < %.2fGB' % (v, a.min_vram)); sys.exit(3)
        if m < a.min_ram:
            print('GATE: ram_free %.2fGB < %.2fGB' % (m, a.min_ram)); sys.exit(3)
        c.execute('INSERT INTO gpu_lock(id,task_id,acquired,heartbeat) VALUES(1,?,?,?) '
                  'ON CONFLICT(id) DO UPDATE SET task_id=?,acquired=?,heartbeat=?',
                  (tid, now, now, tid, now, now))
        c.execute('UPDATE tasks SET state="running", started=? WHERE id=?', (now, tid))
        c.commit(); print('ACQUIRED task', tid, 'vram_free=%.2fGB ram_free=%.2fGB' % (v, m)); return
    if a.cmd == 'release':
        h = holder(c)
        if not h or h[0] != tid:
            print('WARN: not holder'); 
        c.execute('DELETE FROM gpu_lock WHERE id=1 AND task_id=?', (tid,))
        c.execute('UPDATE tasks SET state=?, finished=?, note=? WHERE id=?',
                  ('done' if a.result == 'ok' else 'fail', now, a.note or '', tid))
        c.commit(); print('released task', tid, a.result)

if __name__ == '__main__':
    main()
