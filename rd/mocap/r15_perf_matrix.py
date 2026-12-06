#!/usr/bin/env python
"""R15/R08+R09: tela inference cost breakdown + quantisation matrix.

Answers two questions with measurements, not guesses:

R08 - why is a production window 352 s when R07 measured 93 s?
      The CLI prints a per-stage breakdown (`stages prompt_ms= sheet_ms= guide_ms=
      sound_ms= pack_ms= restore_ms= sample_ms= decode_ms=`), which the serve JSON
      API does not expose (serve.cpp only returns the sums).  So we reproduce the
      production recipe on the CLI, one variable at a time, and attribute the cost.

R09 - do the already-downloaded quantised checkpoints beat int8_convrot without
      losing quality?  Same inputs / seed / prompt / refs / steps / knots, only
      the checkpoint changes.

Every arm writes:
    r15/perf/<arm>.mp4          the clip (for the quality QC)
    r15/perf/<arm>.log          raw stdout
    r15/perf/arms.json          parsed stage breakdown + wall clock, appended

Usage:
    python r15_perf_matrix.py                 # all arms
    python r15_perf_matrix.py --arms base_1344,res832
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time

RD = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # .../tela-native/rd
NATIVE = os.path.dirname(RD)
H3 = os.path.join(NATIVE, 'native', 'build', 'sm120', 'h3.exe')
MODELS = 'D:/Comfy-Desktop/ComfyUI-Shared/models'
DIFF = MODELS + '/diffusion_models'
OUT = os.path.join(RD, 'r15', 'perf')

INT8 = DIFF + '/minimax_h3_ref2va_pruned_int8_convrot.safetensors'
INT4 = DIFF + '/r04_int4_from_int8.safetensors'      # W4A8 (r04 quantize from int8)
NVFP4 = DIFF + '/r04_nvfp4_from_int8.safetensors'    # NVFP4 (r04 quantize from int8)
LORA = 'pika_h3_flex_ref2va_v1_bf16.safetensors:1'
KNOTS = '1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0'

W = os.path.join(RD, 'r14', 'windows', 'wA', 'w301')
SHEET = os.path.join(RD, 'r11', 'shots', '01_job-1795756465806436', 'ref.jpg')
ANCHOR = os.path.join(RD, 'r14', 'refs', 'costume_anchor_01.png')
GUIDE = os.path.join(W, 'guide_shot301_wA.mp4')
WAV = os.path.join(W, 'window.wav')

# Must match the frozen production prompt in r14_window_batch.py (R12: freeze recipe).
PROMPT = ('一袭朱红底金凤凰刺绣的连身及地长裙，抹胸交领上襦与长裙连为一体，'
          '腰部由金凤纹腰链与红色织金腰封完整包覆，绝无露腰；裙摆及地，'
          '广袖红纱飘带，头戴金凤冠，古风宫殿红毯烛光场景；'
          '角色相貌与参考图一致，全身入镜，动作与参考骨架逐帧一致，'
          '镜头稳定，画质清晰，人体结构正确。')
PROMPT_NEG = ('比基尼,泳装,裸露,短裙,露腰,两件式,短上衣,肚兜,脐,腰腹裸露,分体式服装,'
              '变形肢体,多余手臂,多余手指,扭曲脸,文字,水印,字幕')
SEED = '700000000000301'

STAGES = ('prompt_ms sheet_ms guide_ms sound_ms pack_ms restore_ms sample_ms decode_ms')


def parse_log(text):
    """Pull the stage breakdown, the cache line and the per-clip line out of stdout."""
    out = {}
    m = re.search(r'stages\s+(.+)$', text, re.M)
    if m:
        for k, v in re.findall(r'(\w+_ms)=([0-9.]+)', m.group(1)):
            out[k] = float(v)
    m = re.search(r'cache\s+(prompt=\w+\s+sheet=\w+\s+guide=\w+\s+sound=\w+)', text)
    if m:
        out['cache'] = m.group(1)
    m = re.search(r'clip i=1/1.*?hit=(\d+)\s+encode_ms=([0-9.]+)\s+sample_ms=([0-9.]+)'
                  r'\s+decode_ms=([0-9.]+)\s+s=([0-9.]+)', text)
    if m:
        out['hit'] = int(m.group(1))
        out['encode_ms'] = float(m.group(2))
        out['sample_s'] = float(m.group(5))
    return out


def run_arm(arm):
    name = arm['name']
    out_mp4 = os.path.join(OUT, name + '.mp4')
    log_path = os.path.join(OUT, name + '.log')

    refs = [GUIDE] if arm.get('no_images') else [SHEET, ANCHOR, GUIDE]
    refs = refs + [WAV]

    cmd = [H3, 'render',
           '--models', MODELS,
           '--checkpoint', arm['ckpt'],
           '--lora', LORA + (':branch' if arm.get('lora_branch') else ''),
           '--spark', 'on',
           '--prompt', PROMPT,
           '--prompt-neg', PROMPT_NEG,
           '--cfg', '1.0',
           '--steps', str(arm.get('steps', 6)),
           '--seed', SEED,
           '--size', arm.get('size', '1344x768'),
           '--frames', str(arm.get('frames', 124)),
           '--audio', 'forced',
           '--preview', 'off',
           '-o', out_mp4]
    if arm.get('knots'):
        cmd += ['--knots', KNOTS]
    for r in refs:
        cmd += ['--ref', r]

    print('\n[arm] %s  ckpt=%s size=%s frames=%s knots=%s refs=%d'
          % (name, os.path.basename(arm['ckpt']), arm.get('size', '1344x768'),
             arm.get('frames', 124), bool(arm.get('knots')), len(refs)), flush=True)
    t0 = time.time()
    with open(log_path, 'w', encoding='utf-8', errors='replace') as fh:
        p = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, text=True)
    wall = time.time() - t0
    text = open(log_path, encoding='utf-8', errors='replace').read()
    rec = {'name': name, 'wall_s': round(wall, 1), 'rc': p.returncode,
           'ckpt': os.path.basename(arm['ckpt']), 'size': arm.get('size', '1344x768'),
           'frames': arm.get('frames', 124), 'knots': bool(arm.get('knots')),
           'refs': [os.path.basename(r) for r in refs],
           'out': out_mp4 if os.path.exists(out_mp4) else None}
    rec.update(parse_log(text))
    print('[arm] %s wall=%.1fs rc=%d %s' % (name, wall, p.returncode,
          json.dumps({k: rec.get(k) for k in ('prompt_ms', 'sheet_ms', 'guide_ms',
                                              'sound_ms', 'sample_ms', 'decode_ms')})), flush=True)
    return rec


ARMS = [
    # R08: one variable at a time from the production recipe
    dict(name='base_1344', ckpt=INT8),
    dict(name='base_832', ckpt=INT8, size='832x480'),
    dict(name='knots_1344', ckpt=INT8, knots=True),
    dict(name='noimg_1344', ckpt=INT8, no_images=True),
    # R09: swap only the checkpoint
    # R09: swap only the checkpoint.  Pre-quantised W4A4/NVFP4 files are self-contained: the engine
    # refuses :fold (merge) and demands :branch ("fold LoRAs cannot be applied to a pre-quantized
    # self-contained W4A4 checkpoint; use :branch instead"), so those arms pass the adapter branch.
    dict(name='w4a8_1344', ckpt=INT4, lora_branch=True),
    dict(name='nvfp4_1344', ckpt=NVFP4, lora_branch=True),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arms', default='')
    a = ap.parse_args()
    pick = [x.strip() for x in a.arms.split(',') if x.strip()]
    arms = [x for x in ARMS if not pick or x['name'] in pick]
    os.makedirs(OUT, exist_ok=True)
    res_path = os.path.join(OUT, 'arms.json')
    results = json.load(open(res_path, encoding='utf-8')) if os.path.exists(res_path) else []
    for arm in arms:
        try:
            rec = run_arm(arm)
        except Exception as e:                     # noqa: BLE001 - keep the matrix going
            rec = {'name': arm['name'], 'error': '%s: %s' % (type(e).__name__, e)}
            print('[arm] %s FAILED %s' % (arm['name'], rec['error']), flush=True)
        results = [r for r in results if r.get('name') != rec['name']] + [rec]
        json.dump(results, open(res_path, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    print('\n[done] %s' % res_path, flush=True)


if __name__ == '__main__':
    main()
