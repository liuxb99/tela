import pathlib
p = pathlib.Path(r"D:\AI-Design\tela-native\rd\r13\qc\r04_w04_qc.py")
s = p.read_text(encoding="utf-8")
s = s.replace('L.append(f"Open `{PREFIX}identity_sheet.png` 6 centred',
              'L.append(f"Open `{PREFIX}identity_sheet.png`: 6 centred')
p.write_text(s, encoding="utf-8")
import ast
ast.parse(s)
print([l.strip()[:80] for l in s.splitlines() if "identity_sheet.png`" in l])
