import pathlib
p = pathlib.Path(r"D:\AI-Design\tela-native\rd\r13\qc\r04_w04_qc.py")
s = p.read_text(encoding="utf-8")
before = s
s = s.replace('L.append("Open `{PREFIX}identity_sheet.png`:', 'L.append(f"Open `{PREFIX}identity_sheet.png`')
s = s.replace('L.append("`{PREFIX}montage_compare.png` ', 'L.append(f"`{PREFIX}montage_compare.png` ')
p.write_text(s, encoding="utf-8")
print("changed:", s != before)
for l in s.splitlines():
    if "{PREFIX}" in l:
        print(repr(l.strip()[:100]))
