# -*- coding: utf-8 -*-
"""R14 MV task manager (SQLite, resumable, per-shot QC, retry).
DB: rd/mv_tasks/mv_tasks.db  Tables: tasks(id, shot, stage, status, attempts, payload, result, updated).
CLI: init | add | next | mark | report. Designed for the full-MV render pipeline
(each shot = stage rows: blender_passes -> tela_render -> qc -> stitch)."""
import sqlite3, sys, json, time, pathlib
DB = str(pathlib.Path('D:/AI-Design/tela-native/rd/mv_tasks/mv_tasks.db'))

def conn():
    pathlib.Path(DB).parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DB)
    c.execute('PRAGMA journal_mode=WAL')
    return c

def init():
    c = conn()
    c.execute('''CREATE TABLE IF NOT EXISTS tasks(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        shot TEXT NOT NULL, stage TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'todo',
        attempts INTEGER NOT NULL DEFAULT 0, max_attempts INTEGER NOT NULL DEFAULT 3,
        payload TEXT, result TEXT, created REAL, updated REAL,
        UNIQUE(shot, stage))''')
    c.commit()
    print('INIT OK', DB)

def add(shot, stage, payload=''):
    c = conn()
    c.execute('INSERT OR IGNORE INTO tasks(shot,stage,payload,created,updated) VALUES(?,?,?,?,?)',
              (shot, stage, payload, time.time(), time.time()))
    c.commit()
    print('ADDED', shot, stage, c.total_changes)

def nxt(stage=None):
    c = conn()
    q = "SELECT id,shot,stage,payload,attempts FROM tasks WHERE status='todo' ORDER BY shot,id"
    args = []
    if stage:
        q = "SELECT id,shot,stage,payload,attempts FROM tasks WHERE status='todo' AND stage=? ORDER BY shot,id"
        args = [stage]
    r = c.execute(q, args).fetchone()
    if r:
        c.execute("UPDATE tasks SET status='doing', attempts=attempts+1, updated=? WHERE id=?", (time.time(), r[0]))
        c.commit()
    print(json.dumps({'id': r[0], 'shot': r[1], 'stage': r[2], 'payload': r[3], 'attempt': r[4]+1} if r else None))

def mark(tid, status, result=''):
    assert status in ('done', 'failed', 'todo')
    c = conn()
    if status == 'failed':
        # retry until max_attempts, then stay failed
        a = c.execute('SELECT attempts, max_attempts FROM tasks WHERE id=?', (tid,)).fetchone()
        status = 'todo' if (a and a[0] < a[1]) else 'failed'
    c.execute('UPDATE tasks SET status=?, result=?, updated=? WHERE id=?', (status, result, time.time(), tid))
    c.commit()
    print('MARKED', tid, status)

def report():
    c = conn()
    for row in c.execute('''SELECT stage, status, COUNT(*), SUM(CASE WHEN attempts>1 THEN 1 ELSE 0 END)
                           FROM tasks GROUP BY stage, status ORDER BY stage'''):
        print('%-16s %-6s n=%-3d retries=%d' % row)

if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'report'
    {'init': init, 'report': report}.get(cmd, lambda: None)()
    if cmd == 'add':
        add(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else '')
    if cmd == 'next':
        nxt(sys.argv[2] if len(sys.argv) > 2 else None)
    if cmd == 'mark':
        mark(int(sys.argv[2]), sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else '')
