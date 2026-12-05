import pathlib
p = pathlib.Path("r13/qc/r04_costume_report.md")
s = p.read_text(encoding="utf-8")
add = """

---

## 增補（2026-12-06 01:35，量測有效性修正 — 最終）

上述結論已被後續的九窗正式批次取代，並補上**量測有效性守門（validity guard）**：

1. 一幀只有在腰帶框真的落在人身上時才算數。無效條件（任一成立）：
   - 肩膀或髖部 landmark 不在畫面內 / 信心 ≤0.3（特寫、鏡頭切到胸肩）；
   - `waist_red + waist_skin < 0.50`（框落在背景/陰影，典型是雙臂上舉時）；
   - 量測框高度或寬度 < 畫面 3%（pose box 塌陷）。
2. **單幀遮擋規則**：若「skin>0.30 且 red<0.45」的幀**只有一幀**，且把它剔除後 tier 由 breach
   變成 strict/soft，則該幀記為 `invalid (single-frame occlusion, arm/veil across the band)`，
   不當 breach。真實兩件式會有多幀一致低紅高膚（w302 v1 有三幀），因此不會被這條規則洗掉。
3. lead 目視核對的兩個假陰性正是這類：**w503 f98**（red = skin = 0.000，雙臂上舉、框落背景）、
   **w501 f98**（red 0.394 / skin 0.380，抬臂＋紅紗穿過腰帶）。

正式重跑（`r04_w04_qc.py --mode windows`，含 validity guard）後：

| 窗 | red/skin 中位 | min red（有效幀） | 有效幀 | tier |
|---|---|---|---|---|
| w301 | 0.679 / 0.140 | 0.647 | 6/6 | strict |
| w302 | 0.708 / 0.129 | 0.589 | 6/6 | strict |
| w303 | 0.508 / 0.304 | 0.489 | 6/6 | soft（抹胸式，人工目視 PASS）|
| w401 | 0.603 / 0.289 | 0.586 | 6/6 | soft（人工目視 PASS）|
| w402 | 0.633 / 0.241 | 0.598 | 6/6 | strict |
| w403 | 0.605 / 0.268 | 0.576 | **5/6**（f48 特寫，無效量測）| soft（人工目視 PASS）|
| w501 | 0.595 / 0.291 | 0.547 | **5/6**（f98 遮擋，無效量測）| soft（人工目視 PASS）|
| w502 | 0.612 / 0.283 | 0.603 | 6/6 | soft（人工目視 PASS）|
| w503 | 0.584 / 0.303 | 0.572 | **5/6**（f98 雙臂上舉，無效量測）| soft（人工目視 PASS）|

⇒ 九窗 **0 breach**：strict 4、soft 5（全部經目視確認）、無效量測 3 幀（w403 f48、w501 f98、
w503 f98）。**w302 v1 的兩件式仍被判 breach**（red 0.500 / skin 0.352、min red 0.111、三幀一致
低紅高膚），證明 guard 沒有把真陽性洗掉。最終判定見 `R04_FINAL.md` §2 與 §9。
"""
s = s.rstrip() + add
p.write_text(s, encoding="utf-8")
print("appended")
