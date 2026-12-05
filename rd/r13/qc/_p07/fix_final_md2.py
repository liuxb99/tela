import pathlib
p = pathlib.Path("r13/qc/R04_FINAL.md")
s = p.read_text(encoding="utf-8")
s = s.replace("does **not** rescue it: on 5 of 6 windows with enough\ncuts the full-window r is *higher* than the cut-free r",
              "does **not** rescue it: on 5 of the 9 windows the full-window r is\n*higher* than the cut-free r")
s = s.replace("guide\u2194clip energy r is only\n   **0.10\u20130.52** (wC 0.015\u20130.36, wA 0.05\u20130.32, wB 0.11\u20130.52), while gen\u2194guide is 0.27\u20130.64.",
              "guide\u2194clip energy r is only\n   **0.015\u20130.52** (wC 0.015\u20130.36, wA 0.05\u20130.32, wB 0.07\u20130.52), while gen\u2194guide is\n   \u22120.13\u20130.64 (seven of nine windows positive).")
p.write_text(s, encoding="utf-8")
print("ok")
