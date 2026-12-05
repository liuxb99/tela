import pathlib

p = pathlib.Path(r"D:\AI-Design\tela-native\rd\r13\qc\r04_wA_preflight.md")
t = p.read_text(encoding="utf-8").replace("\r", "\n")
i = t.find("## 增補 v2")
assert i > 0
head = t[:i].rstrip() + "\n"

sec = """
## 增補 v2（00:19）— conservative cleaner 版 guide 重測

lead 於 00:13:39–00:14:31 重寫了 wA 的三支 guide，cleaner 改 conservative（只殺整人翻倒 tilt>55° 或
root 瞬移 >45°/frame，壞幀用 HOLD 而非 slerp）。以下為新 guide 的實測，與 v1 並列：

| 窗 | guide det (v1→v2) | cleaner 插值 (v1→v2) | usable 幀 | clip→guide 全片 rigid (n) | clip→guide usable rigid (n) |
|---|---|---|---|---|---|
| w301 | 0.444 → **0.573** | 0.5403 → **0.2823** | 40 → **49** | 0.5829 (14) → **0.4446 (21)** | 0.5148 (2) → **0.2914 (9)** |
| w302 | 0.677 → **0.371** | 0.7258 → **0.3065** | 24 → 38 | 0.5394 (25) → **0.4979 (17)** | (~0.60) (5) → 0.7292 (8) |
| w303 | 0.419 → 0.419 | 0.4516 → 0.4516 | 38 | — → 0.5328 (16) | — → 0.4432 (8) |

判讀：

1. **w301 全面改善**：插值率砍半、可用幀 +22%、全片地板 −24% ⇒ **值得用它重渲 tela**（prompt 仍鎖長裙）。
2. **w302 矛盾**：插值率大幅下降（0.726→0.307）、全片地板小幅改善，但 guide 偵測率從 0.677 掉到 0.371、
   usable-frame 地板從 ~0.60 升到 0.729 ⇒ HOLD 策略讓可用幀的姿態更歪。**先目視 guide v2 w302 再決定是否重渲**。
3. **w303 沒變**（cleaner 0.4516）：它的問題在服裝（waist red 0.101 / skin 0.820 = 胸衣＋全裸腰），
   不是 guide；重渲時 prompt/negative 必須加「胸衣、肚兜、露臍、腰鏈、兩件式」。

三支 tela 都是 v1 guide 的產物，因此 `r04_wA_metrics.json` 的 gen→guide 是「舊 gen vs 新 guide」，
**不可當驗收**，只能當趨勢（w301 0.192、w302 0.4695、w303 0.3014）。重渲後再跑
`r04_w04_qc.py --mode windows --dir "r14\\windows\\wA" --tag wA` 才是可比的一輪。
"""

p.write_text(head + sec, encoding="utf-8")
print("rewritten:", p, "chars", len(head + sec))
