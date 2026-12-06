"""R04 (R15): build the 100%-coverage dance MV clip list and assemble it.

The R14 nine-window MV left gaps: dance blocks A/B/C were only partially covered
(w601/w602/w603 were generated afterwards to close the seams). This script emits
one merged clips json in *timeline order* and hands it to `mvpipe assemble`, which
hard-checks frames per segment, total frames, A/V sync and audio cross-correlation
against the original soundtrack.

Coverage after this build (source.mp4, 24fps):
  A 45.000000 .. 62.500000  (48 + 124*3 frames)
  B 89.000000 .. 107.000000 (124*3 + 60 frames)
  C 138.000000 .. 155.000000 (124*3 + 36 frames)
  total 1260 frames = 52.500000 s

Two intentional cut points (block boundaries) are marked cut=true:
  A->B 62.5 -> 89.0 (+26.5 s)   B->C 107.0 -> 138.0 (+31.0 s)
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

RD = Path(__file__).resolve().parents[1]
WROOT = RD / 'r14' / 'windows'

# (tag, window name, intentional-cut-at-this-segment-start)
PLAN = [
    ('wD', 'w601', False),   # A head 45.000 -> 47.000 (48f)
    ('wA', 'w301', False),   # 47.000 -> 52.167
    ('wA', 'w302', False),   # 52.167 -> 57.333
    ('wA', 'w303', False),   # 57.333 -> 62.500
    ('wB', 'w401', True),    # B 89.000 -> 94.167  (jump from 62.5)
    ('wB', 'w402', False),   # 94.167 -> 99.333
    ('wB', 'w403', False),   # 99.333 -> 104.500
    ('wD', 'w602', False),   # 104.500 -> 107.000 (60f)
    ('wC', 'w501', True),    # C 138.000 -> 143.167 (jump from 107.0)
    ('wC', 'w502', False),   # 143.167 -> 148.333
    ('wC', 'w503', False),   # 148.333 -> 153.500
    ('wD', 'w603', False),   # 153.500 -> 155.000 (36f)
]


def load_state(tag):
    p = RD / 'r14' / ('windows_%s.json' % tag)
    if not p.is_file():
        raise SystemExit('missing state: %s' % p)
    return json.loads(p.read_text(encoding='utf-8'))


def tela_frames(w, tag):
    stages = w.get('stages') or {}
    t = stages.get('tela') or {}
    if t.get('frames'):
        return int(t['frames'])
    return int(w.get('motion_frames') or 0) or None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='cover', help='output tag (clips_<tag>.json / mv_<tag>.mp4)')
    ap.add_argument('--assemble', action='store_true')
    ap.add_argument('--out', default=None)
    ap.add_argument('--no-verify', action='store_true')
    args = ap.parse_args()

    states = {}
    clips = []
    missing = []
    for tag, name, cut in PLAN:
        if tag not in states:
            states[tag] = load_state(tag)
        st = states[tag]
        w = next((x for x in st['windows'] if x.get('name') == name), None)
        if w is None:
            raise SystemExit('window %s not in windows_%s.json' % (name, tag))
        d = WROOT / tag / name
        f = d / ('tela_%s_%s.mp4' % (name, tag))
        if not f.is_file():
            missing.append(str(f))
            continue
        nf = tela_frames(w, tag)
        if nf is None:
            raise SystemExit('cannot infer frames for %s/%s' % (tag, name))
        clips.append({
            't': round(float(w['t']), 6),
            'clip': str(f).replace('\\', '/'),
            'frames': nf,
            'cut': bool(cut),
            'window': '%s/%s' % (tag, name),
        })

    if missing:
        for m in missing:
            print('MISSING %s' % m)
        raise SystemExit('%d of %d clips missing (render them first)' % (len(missing), len(PLAN)))

    src = states['wA'].get('src')
    payload = {'src': src, 'fps': float(states['wA'].get('fps') or 24), 'clips': clips}
    jout = RD / 'r14' / ('clips_%s.json' % args.tag)
    jout.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')

    total = sum(c['frames'] for c in clips)
    print('clips  : %d windows, %d frames = %.6f s' % (len(clips), total, total / 24.0))
    print('span   : %.6f .. %.6f (source timeline)' % (clips[0]['t'],
                                                       clips[-1]['t'] + clips[-1]['frames'] / 24.0))
    for i, c in enumerate(clips):
        gap = '' if i == 0 else ('  cut +%.3fs' % (c['t'] - (clips[i - 1]['t'] + clips[i - 1]['frames'] / 24.0)))
        print('  %2d %-10s t=%10.6f f=%3d %s%s' % (i, c['window'], c['t'], c['frames'],
                                                   'CUT' if c['cut'] else '   ', gap))
    print('json   : %s' % jout)

    if not args.assemble:
        return 0
    out = args.out or str(RD / 'r14' / ('mv_%s.mp4' % args.tag))
    cmd = [sys.executable, str(RD / 'mvpipe' / 'mvpipe.py'), 'assemble',
           '--tag', args.tag, '--windows', str(jout), '--out', out,
           '--require-contiguous']
    if args.no_verify:
        cmd.append('--no-verify')
    print('RUN    : %s' % ' '.join(cmd))
    rc = subprocess.call(cmd)
    print('ASSEMBLE rc=%d out=%s' % (rc, out))
    return rc


if __name__ == '__main__':
    sys.exit(main())
