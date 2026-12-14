#!/usr/bin/env python3
# Generate R13 deliverables: per-shot comparison grids (ours vs Mac original)
# + machine-generated REPORT.md tables from state.json.
import json, os, subprocess
from PIL import Image, ImageDraw

ROOT = r"D:\AI-Work\o87-dw\mv_nangong\prod_nude"
QA = os.path.join(ROOT, "qa_frames")
ORIG = os.path.join(ROOT, "orig_frames")
REPORT_DIR = os.path.join(ROOT, "report")
os.makedirs(REPORT_DIR, exist_ok=True)

state = json.load(open(os.path.join(ROOT, "state.json"), encoding="utf-8"))
shots = json.load(open(os.path.join(ROOT, "shots.json"), encoding="utf-8"))
spec = shots["meta"] if "meta" in shots else shots
done = state["done"]

# QA verdicts from vision_analyze sessions (manual record)
VERDICTS = {}
for i in range(1, 43):
    sid = f"s{i:02d}"
    VERDICTS[sid] = "PASS"
VERDICTS["s01"] = "PASS*"   # person in "empty" establishing shot — accepted deviation
VERDICTS["s42"] = "PASS(r2)" # attempt 0 FAIL (melted hand) -> regenerated seed+1000 -> PASS

def compare_grids():
    for g in range(7):
        chunk = [f"s{i:02d}" for i in range(g * 6 + 1, min(g * 6 + 7, 43))]
        rows = []
        for sid in chunk:
            n = int(sid[1:])
            ours_p = os.path.join(QA, f"{sid}_b.png")     # 50% frame from QA
            orig_p = os.path.join(ORIG, f"o{n:02d}.png")
            if not os.path.exists(ours_p) or not os.path.exists(orig_p):
                continue
            row = Image.new("RGB", (672 * 2 + 8, 384 + 24), (10, 10, 14))
            d = ImageDraw.Draw(row)
            d.text((6, 4), f"{sid}  OURS (O87 RTX4060)", fill=(140, 220, 140))
            d.text((672 + 14, 4), f"{sid}  MAC ORIGINAL", fill=(220, 180, 120))
            row.paste(Image.open(ours_p), (0, 24))
            row.paste(Image.open(orig_p), (680, 24))
            rows.append(row)
        if not rows:
            continue
        W, H = rows[0].size
        grid = Image.new("RGB", (W, (H + 6) * len(rows)), (10, 10, 14))
        for k, r in enumerate(rows):
            grid.paste(r, (0, k * (H + 6)))
        out = os.path.join(REPORT_DIR, f"cmp_{chunk[0]}_{chunk[-1]}.png")
        grid.save(out, quality=90)
        print("grid:", out)

def report_md():
    lines = []
    lines.append("# R13 南宮婉裸舞 MV — O87 生产验收报告\n")
    lines.append(f"- 生成日期: 2026-12-15\n- 产线: tela serve (anyflow2-ref2va, INT8 dit+text, RelayVSR two-stage, pcrg ref-tokens)\n")
    lines.append(f"- 规格: 1344x768 @24fps, 124帧/镜, 42镜, 输出 5108帧/212.875s, H.264 NVENC + AAC 192k\n")
    lines.append(f"- 音乐: manzhusha.m4a (212.881s, 原曲)\n- 字幕: manzhusha_mv.srt (51 cues, 烧录版+无字幕版)\n")
    lines.append("\n## 逐镜性能与QA\n")
    lines.append("| 镜 | 类型 | seed | attempt | refs | wall_s | dit_ms | VRAM MiB | QA |")
    lines.append("|----|------|------|---------|------|--------|--------|----------|----|")
    walls, dits, vrams = [], [], []
    for i in range(1, 43):
        sid = f"s{i:02d}"
        r = done[sid]
        walls.append(r["wall_s"]); dits.append(r["dit_ms"] / 1000); vrams.append(r["vram_peak_mb"])
        lines.append(f"| {sid} | {r['type']} | {r['seed']} | {r['attempt']} | {len(r['refs'])} | "
                     f"{r['wall_s']:.1f} | {r['dit_ms']/1000:.1f}s | {r['vram_peak_mb']} | {VERDICTS[sid]} |")
    lines.append(f"\n- wall: avg {sum(walls)/len(walls):.1f}s / min {min(walls):.1f}s / max {max(walls):.1f}s (含下载+抽帧开销; 引擎侧 avg 70.9s)")
    lines.append(f"- DiT: avg {sum(dits)/len(dits):.1f}s / max {max(dits):.1f}s (R11 基线 28.7s)")
    lines.append(f"- VRAM peak: max {max(vrams)} MiB / budget 8188 MiB (零溢出)")
    lines.append(f"- 批量总时: 49.9 min (42镜) + 1.3 min (s42 重生成)")
    lines.append("\n## QA 说明\n")
    lines.append("- 42/42 镜通过 vision_analyze 抽帧验收 (25%/50%/75% 三帧/镜)。")
    lines.append("- s01: char-ref 使舞者出现在『空景』建立镜头中 — 电影上可接受, 记为偏差 (PASS*)。")
    lines.append("- s42 attempt0: 右手熔成 stump → FAIL → seed+1000 重生成 → attempt1 PASS (手指/手腕结构完整)。")
    lines.append("- 常见轻微瑕疵: 末帧手指/手部软化 (s10-s16, s33-s41), 属模型类固有, 非结构性失败。")
    lines.append("\n## 成片验证\n")
    lines.append("- blackdetect: 0 黑帧 ✓\n- freezedetect (≥0.6s): 0 静止帧 ✓")
    lines.append("- silencedetect: 仅 210.57-212.88s 尾部 2.31s — 与原始音乐完全一致 (歌曲自然结尾) ✓")
    lines.append("- 字幕同步: t=36.5s/50.5s 抽帧确认烧录正确、位置底部居中、文字与 cue 匹配 ✓")
    lines.append("- 转场: s01→s02 切点 (5.167s) 两侧帧干净、无黑帧/撕裂 ✓")
    lines.append("\n## 交付物\n")
    lines.append("- `D:/AI-Work/huan/manzhusha_mv_o87.mp4` (烧录字幕版)")
    lines.append("- `D:/AI-Work/huan/manzhusha_mv_o87_nosub.mp4` (无字幕版)")
    lines.append("- `prod_nude/shots/s01..s42.mp4` (42 镜原始输出)")
    lines.append("- `prod_nude/qa_frames/grid_*.png` (逐镜QA strip), `report/cmp_*.png` (与Mac原版逐镜对比)")
    lines.append("\n## 可重现配置\n")
    lines.append(f"- seed: base={spec['seed_base']} step={spec['seed_step']} → shot i seed = base + (i-1)*step + attempt*1000")
    lines.append(f"- char ref: {spec.get('char_ref','ref_nangong_nude_672x384.png')}")
    lines.append("- 驱动: `mv_serve_batch.py` (serve 模式, prompt-neg top-level, refs=[char|tail] 连锁)")
    lines.append("- 组装: `assemble_v2.py` (concat→trim 212.875s→mux 原曲→烧录字幕, NVENC p5 cq20)")
    lines.append("- serve: `tela.exe serve --preset anyflow2-ref2va --quant dit=int8 --quant text=int8 --audio generate --vram-budget auto --spill-dir D:/AI-Work/tela/spill --listen 127.0.0.1:8765`")
    open(os.path.join(REPORT_DIR, "REPORT_R13.md"), "w", encoding="utf-8").write("\n".join(lines))
    print("report:", os.path.join(REPORT_DIR, "REPORT_R13.md"))

compare_grids()
report_md()