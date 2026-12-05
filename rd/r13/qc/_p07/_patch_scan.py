import pathlib
p = pathlib.Path(r"D:\AI-Design\tela-native\rd\r13\qc\r03_window_scan.py")
s = p.read_text(encoding="utf-8")
rep = [
 ('"full_body_definition": "l_sh,r_sh,l_hip,r_hip,l_kn,r_kn,l_an,r_an visibility>0.5",',
  '"full_body_definition": "the 8 key joints are inside the image (0<=x<=1, 0<=y<=1) and presence>0.3",'),
 ('f"- score = 0.45*full_body_rate + 0.20*det_rate + 0.15*min(body_fill/0.55,1) + 0.10*min(torso_fill/0.16,1) + 0.10*(1-min(cut,4)/4)",',
  'f"- score = 0.40*full_body_rate + 0.15*key_inframe + 0.15*det_rate + 0.12*min(body_fill/0.55,1) + 0.08*min(torso_fill/0.16,1) + 0.10*(1-min(cut,4)/4)",'),
 ('cands.sort(key=lambda c: (c["det_rate_sum"], c["score_sum"]), reverse=True)',
  'cands.sort(key=lambda c: (c["det_rate_sum"], c["score_sum"]), reverse=True)\n'
  '    by_score = sorted(cands, key=lambda c: (c["score_sum"], c["det_rate_sum"]), reverse=True)'),
 ('data["best_triplets"] = cands[:3]',
  'data["best_triplets"] = cands[:3]\n    data["best_triplets_by_score"] = by_score[:3]'),
 ('"| t (s) | det_rate | full_body | body_fill | torso_fill | cuts | score |",\n'
  '              "|---|---|---|---|---|---|---|"]',
  '"| t (s) | det_rate | full_body | key_inframe | body_fill | torso_fill | cuts | score |",\n'
  '              "|---|---|---|---|---|---|---|---|"]'),
 ('L.append(f"| {w[\'t\']:.2f} | {w[\'det_rate\']:.3f} | {w[\'full_body_rate\']:.3f} | "\n'
  '                     f"{w[\'body_fill_ratio\']:.3f} | {w[\'torso_fill_ratio\']:.3f} | "\n'
  '                     f"{w[\'cut_count\']} | {w[\'score\']:.4f} |")',
  'L.append(f"| {w[\'t\']:.2f} | {w[\'det_rate\']:.3f} | {w[\'full_body_rate\']:.3f} | "\n'
  '                     f"{w[\'key_inframe_rate\']:.3f} | {w[\'body_fill_ratio\']:.3f} | "\n'
  '                     f"{w[\'torso_fill_ratio\']:.3f} | {w[\'cut_count\']} | {w[\'score\']:.4f} |")'),
]
for a, b in rep:
    if a not in s:
        print("MISS:", a[:70])
    s = s.replace(a, b)
p.write_text(s, encoding="utf-8")
print("patched")
