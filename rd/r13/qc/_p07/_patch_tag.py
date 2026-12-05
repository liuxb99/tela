"""Add --tag / prefix support to r04_w04_qc.py so a non-w04 batch can write official
deliverables in rd\\r13\\qc with its own prefix instead of a _run_<name> folder."""
import pathlib, re

p = pathlib.Path(r"D:\AI-Design\tela-native\rd\r13\qc\r04_w04_qc.py")
s = p.read_text(encoding="utf-8")

# 1) module-level prefix (default keeps today's w04 names)
if "PREFIX = " not in s:
    s = s.replace(
        'SEED = 1234',
        'SEED = 1234\n# Output filename prefix; `--tag wA` switches this to "r04_wA_".\nPREFIX = "r04_w04_"',
        1)

# 2) hardcoded filenames -> PREFIX based
s = s.replace('(outdir / "r04_w04_report.md")', '(outdir / f"{PREFIX}report.md")')
s = s.replace('(outdir / "r04_w04_montage_compare.png")', '(outdir / f"{PREFIX}montage_compare.png")')
s = s.replace('(outdir / "r04_w04_identity_sheet.png")', '(outdir / f"{PREFIX}identity_sheet.png")')
s = s.replace('(outdir / "r04_w04_per_frame.csv")', '(outdir / f"{PREFIX}per_frame.csv")')
s = s.replace('(outdir / "r04_w04_metrics.json")', '(outdir / f"{PREFIX}metrics.json")')

# 3) report text that names the files
s = s.replace('for f_, d_ in (("r04_w04_metrics.json"', 'for f_, d_ in ((f"{PREFIX}metrics.json"')
s = s.replace('("r04_w04_report.md", "this file")', '(f"{PREFIX}report.md", "this file")')
s = s.replace('("r04_w04_montage_compare.png", "clip / guide / gen, 6 frames per row")',
              '(f"{PREFIX}montage_compare.png", "clip / guide / gen, 6 frames per row")')
s = s.replace('("r04_w04_identity_sheet.png", "6 centred frames per window for the 1-10 score")',
              '(f"{PREFIX}identity_sheet.png", "6 centred frames per window for the 1-10 score")')
s = s.replace('("r04_w04_per_frame.csv", "per-window per-frame errors and energies")',
              '(f"{PREFIX}per_frame.csv", "per-window per-frame errors and energies")')
s = s.replace('Open `r04_w04_identity_sheet.png`:', 'Open `{PREFIX}identity_sheet.png`:')
s = s.replace('`r04_w04_montage_compare.png` — per window three rows:',
              '`{PREFIX}montage_compare.png` — per window three rows:')

# 4) CLI: --tag
s = s.replace('''        elif a == "--dir" and i + 2 <= len(sys.argv[1:]):''',
              '''        elif a == "--tag" and i + 2 <= len(sys.argv[1:]):
            tag = sys.argv[i + 2]
        elif a.startswith("--tag="):
            tag = a.split("=", 1)[1]
        elif a == "--dir" and i + 2 <= len(sys.argv[1:]):''', 1)
s = s.replace('''    mode = "windows"
    root = None''', '''    mode = "windows"
    root = None
    tag = None''', 1)

# 5) outdir rule: an explicit tag means "official deliverable, write straight into QC"
s = s.replace('''    elif root is not None and root.resolve() != W04.resolve():''',
              '''    elif tag:
        globals()["PREFIX"] = f"r04_{tag}_"
        outdir = QC
    elif root is not None and root.resolve() != W04.resolve():''', 1)

p.write_text(s, encoding="utf-8")
print("PREFIX lines:", [l for l in s.splitlines() if "PREFIX" in l][:14])
print("tag parse:", [l for l in s.splitlines() if "--tag" in l])
