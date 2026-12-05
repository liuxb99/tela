import pathlib
p = pathlib.Path("r13/qc/R04_FINAL.md")
s = p.read_text(encoding="utf-8")
s = s.replace("""Excluding
**w303** (the one strapless/bandeau variant, whose chest cut differs from the other eight), the
cross-window pairs sit at 0.84–0.97 hist / 0.79–0.98 face; w303 is \u2265 0.60 hist vs everything and
0.77–0.85 face, i.e. the same character with a slightly different bodice, not a different person.""",
"""Excluding
**w303** (the one strapless/bandeau variant, whose chest cut differs from the other eight), the
remaining 55 pairs sit at **0.769–0.968 hist (mean 0.892) / 0.810–0.983 face (mean 0.914)**;
w303's eleven pairs are 0.414–0.736 hist but 0.773–0.849 face, i.e. the same character with a
different bodice cut, not a different person.""")
s = s.replace("| w201 | 0.138 (5.34) | 0.250 (29) | 0.3072 | 0.814 | 0.5599 @ \u221210.7 | 0.9999 | 0.610/0.226 (0.603, 5/6) | strict | 8.0 |",
              "| w201 | 0.138 (5.34) | 0.250 (29) | 0.3072 | 0.814 | 0.5599 @ \u221210.7 | 0.9999 | 0.610/0.226 (0.603, 5/6) | strict | 7.5 |")
s = s.replace("| w203 | 0.213 (3.65) | 0.396 (34) | 0.4826 | 0.821 | \u22120.0064 @ +4.2 | 0.9999 | 0.746/0.123 (0.675, 6/6) | strict | 7.0 |",
              "| w203 | 0.213 (3.65) | 0.396 (34) | 0.4826 | 0.821 | \u22120.0064 @ +4.2 | 0.9999 | 0.746/0.123 (0.675, 6/6) | strict | 7.5 |")
p.write_text(s, encoding="utf-8")
print("ok")
