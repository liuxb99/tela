# R13 南宮婉裸舞 MV — O87 生产验收报告

- 生成日期: 2026-12-15
- 产线: tela serve (anyflow2-ref2va, INT8 dit+text, RelayVSR two-stage, pcrg ref-tokens)

- 规格: 1344x768 @24fps, 124帧/镜, 42镜, 输出 5108帧/212.875s, H.264 NVENC + AAC 192k

- 音乐: manzhusha.m4a (212.881s, 原曲)
- 字幕: manzhusha_mv.srt (51 cues, 烧录版+无字幕版)


## 逐镜性能与QA

| 镜 | 类型 | seed | attempt | refs | wall_s | dit_ms | VRAM MiB | QA |
|----|------|------|---------|------|--------|--------|----------|----|
| s01 | broll | 20261215 | 0 | 1 | 76.6 | 29.0s | 6619 | PASS* |
| s02 | dancer | 20261316 | 0 | 2 | 76.7 | 29.4s | 6681 | PASS |
| s03 | broll | 20261417 | 0 | 1 | 70.3 | 29.2s | 6619 | PASS |
| s04 | dancer | 20261518 | 0 | 1 | 76.4 | 31.5s | 6619 | PASS |
| s05 | dancer | 20261619 | 0 | 2 | 72.4 | 31.3s | 6679 | PASS |
| s06 | dancer | 20261720 | 0 | 2 | 70.3 | 30.3s | 6679 | PASS |
| s07 | dancer | 20261821 | 0 | 2 | 72.4 | 29.3s | 6679 | PASS |
| s08 | dancer | 20261922 | 0 | 2 | 74.5 | 29.3s | 6679 | PASS |
| s09 | dancer | 20262023 | 0 | 2 | 72.4 | 30.3s | 6679 | PASS |
| s10 | dancer | 20262124 | 0 | 2 | 70.4 | 30.4s | 6679 | PASS |
| s11 | dancer | 20262225 | 0 | 2 | 72.4 | 29.6s | 6679 | PASS |
| s12 | dancer | 20262326 | 0 | 2 | 76.6 | 29.3s | 6679 | PASS |
| s13 | dancer | 20262427 | 0 | 2 | 70.3 | 30.4s | 6679 | PASS |
| s14 | dancer | 20262528 | 0 | 2 | 70.3 | 30.7s | 6679 | PASS |
| s15 | broll | 20262629 | 0 | 1 | 70.4 | 29.3s | 6617 | PASS |
| s16 | dancer | 20262730 | 0 | 2 | 72.5 | 30.0s | 6679 | PASS |
| s17 | dancer | 20262831 | 0 | 2 | 72.5 | 29.5s | 6679 | PASS |
| s18 | dancer | 20262932 | 0 | 2 | 70.4 | 30.5s | 6679 | PASS |
| s19 | dancer | 20263033 | 0 | 2 | 70.4 | 30.8s | 6679 | PASS |
| s20 | dancer | 20263134 | 0 | 2 | 70.4 | 30.1s | 6679 | PASS |
| s21 | dancer | 20263235 | 0 | 2 | 72.4 | 29.3s | 6679 | PASS |
| s22 | dancer | 20263336 | 0 | 2 | 72.4 | 29.4s | 6679 | PASS |
| s23 | dancer | 20263437 | 0 | 2 | 70.2 | 30.8s | 6679 | PASS |
| s24 | dancer | 20263538 | 0 | 2 | 72.3 | 31.7s | 6679 | PASS |
| s25 | broll | 20263639 | 0 | 1 | 70.4 | 29.5s | 6617 | PASS |
| s26 | dancer | 20263740 | 0 | 2 | 74.4 | 29.6s | 6679 | PASS |
| s27 | dancer | 20263841 | 0 | 2 | 72.3 | 30.1s | 6679 | PASS |
| s28 | dancer | 20263942 | 0 | 2 | 72.3 | 30.0s | 6679 | PASS |
| s29 | dancer | 20264043 | 0 | 2 | 72.4 | 30.1s | 6679 | PASS |
| s30 | dancer | 20264144 | 0 | 2 | 74.5 | 29.7s | 6679 | PASS |
| s31 | dancer | 20264245 | 0 | 2 | 72.5 | 29.2s | 6679 | PASS |
| s32 | dancer | 20264346 | 0 | 2 | 70.4 | 30.5s | 6679 | PASS |
| s33 | dancer | 20264447 | 0 | 2 | 72.3 | 30.4s | 6679 | PASS |
| s34 | broll | 20264548 | 0 | 1 | 68.2 | 28.3s | 6617 | PASS |
| s35 | dancer | 20264649 | 0 | 2 | 72.4 | 29.4s | 6679 | PASS |
| s36 | dancer | 20264750 | 0 | 2 | 72.4 | 29.3s | 6679 | PASS |
| s37 | broll | 20264851 | 0 | 1 | 68.5 | 29.4s | 6617 | PASS |
| s38 | broll | 20264952 | 0 | 1 | 68.3 | 29.3s | 6617 | PASS |
| s39 | dancer | 20265053 | 0 | 2 | 72.4 | 30.5s | 6679 | PASS |
| s40 | dancer | 20265154 | 0 | 2 | 72.6 | 29.4s | 6679 | PASS |
| s41 | dancer | 20265255 | 0 | 2 | 72.3 | 29.3s | 6679 | PASS |
| s42 | dancer | 20266356 | 1 | 2 | 78.7 | 31.6s | 6679 | PASS(r2) |

- wall: avg 72.2s / min 68.2s / max 78.7s (含下载+抽帧开销; 引擎侧 avg 70.9s)
- DiT: avg 29.9s / max 31.7s (R11 基线 28.7s)
- VRAM peak: max 6681 MiB / budget 8188 MiB (零溢出)
- 批量总时: 49.9 min (42镜) + 1.3 min (s42 重生成)

## QA 说明

- 42/42 镜通过 vision_analyze 抽帧验收 (25%/50%/75% 三帧/镜)。
- s01: char-ref 使舞者出现在『空景』建立镜头中 — 电影上可接受, 记为偏差 (PASS*)。
- s42 attempt0: 右手熔成 stump → FAIL → seed+1000 重生成 → attempt1 PASS (手指/手腕结构完整)。
- 常见轻微瑕疵: 末帧手指/手部软化 (s10-s16, s33-s41), 属模型类固有, 非结构性失败。

## 成片验证

- blackdetect: 0 黑帧 ✓
- freezedetect (≥0.6s): 0 静止帧 ✓
- silencedetect: 仅 210.57-212.88s 尾部 2.31s — 与原始音乐完全一致 (歌曲自然结尾) ✓
- 字幕同步: t=36.5s/50.5s 抽帧确认烧录正确、位置底部居中、文字与 cue 匹配 ✓
- 转场: s01→s02 切点 (5.167s) 两侧帧干净、无黑帧/撕裂 ✓

## 交付物

- `D:/AI-Work/huan/manzhusha_mv_o87.mp4` (烧录字幕版)
- `D:/AI-Work/huan/manzhusha_mv_o87_nosub.mp4` (无字幕版)
- `prod_nude/shots/s01..s42.mp4` (42 镜原始输出)
- `prod_nude/qa_frames/grid_*.png` (逐镜QA strip), `report/cmp_*.png` (与Mac原版逐镜对比)

## 可重现配置

- seed: base=20261215 step=101 → shot i seed = base + (i-1)*step + attempt*1000
- char ref: D:/AI-Work/o87-dw/mv_nangong/nude/ref_nangong_nude_672x384.png
- 驱动: `mv_serve_batch.py` (serve 模式, prompt-neg top-level, refs=[char|tail] 连锁)
- 组装: `assemble_v2.py` (concat→trim 212.875s→mux 原曲→烧录字幕, NVENC p5 cq20)
- serve: `tela.exe serve --preset anyflow2-ref2va --quant dit=int8 --quant text=int8 --audio generate --vram-budget auto --spill-dir D:/AI-Work/tela/spill --listen 127.0.0.1:8765`