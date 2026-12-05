import pathlib
p = pathlib.Path(r"D:\AI-Design\tela-native\rd\r13\qc\_p07\probe_w04_guides.py")
s = p.read_text(encoding="utf-8")
reps = [
    ('print(f"[w{idx}] clip-vs-guide', 'print(f"[{name}] clip-vs-guide'),
    ('print(f"[w{idx}] clip ', 'print(f"[{name}] clip '),
    ('out["windows"][f"w{idx}"] = win', 'out["windows"][name] = win'),
    ('f"w{idx}: CLIP (top)', 'f"{name}: CLIP (top)'),
    ('QC / "r04_w04_guide_preflight.json"', 'QC / f"r04_{tag}_guide_preflight.json"'),
    ('QC / "r04_w04_guide_preflight.png"', 'QC / f"r04_{tag}_guide_preflight.png"'),
    ('rep = d / "motion_clean_report.json"', 'rep = clip_p.parent / "motion_clean_report.json"'),
]
for a, b in reps:
    if a in s:
        s = s.replace(a, b)
    else:
        print("MISS:", a)
p.write_text(s, encoding="utf-8")
print("remaining idx refs:", [l for l in s.splitlines() if "idx]" in l])
