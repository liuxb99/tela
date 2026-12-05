# R04 交付驗收 — w04 三窗（t = 89.00 / 94.17 / 99.33 s）

> 對象：`rd\r14\windows\w04\w20{1,2,3}\tela_w20N_w04.mp4`（1344×768 / 124f / 24fps / 5.17s，含音軌）
> 條件（guide）：`guide_shot20N_w04.mp4`（同一批 23:28 版，aggressive cleaner）
> 真值：`clip.mp4`（原片 1280×720 同窗）
> 後端：MediaPipe PoseLandmarker（tasks/IMAGE, CPU, 33 landmarks）；2D only
> 產生：`r04_w04_qc.py --mode windows`，2026-12-06 00:17，56.5 s
> 這三個 tela 與當時的 guide 同版（guide 23:28–23:29、tela 23:36–23:48），所以 gen→guide 是**同一對**、可比。

## 1) 驗收數字（固定欄位）

| 窗 | gen det | 可用幀 | gen→guide med | gen→guide rigid | p95 | 角度 med | null z | gen→clip rigid (n) | clip→guide 地板 rigid (n) | **ratio** | **vs 天花板** |
|---|---|---|---|---|---|---|---|---|---|---|---|
| w201 | 0.79 | 54 (43.5%) | 0.1383 | 0.1261 | 0.2742 | 10.5° | **5.34** | 0.2502 (29) | 0.3072 (57) | **0.814** | **PASS** |
| w202 | 0.79 | 38 (30.6%) | 0.1269 | 0.1118 | 0.7095 | 29.5° | **5.18** | 0.4163 (13) | 0.3825 (14) | **1.088** | **PASS** |
| w203 | 0.81 | 46 (37.1%) | 0.2125 | 0.1862 | 0.9599 | 29.1° | **3.65** | 0.3960 (34) | 0.4826 (43) | **0.821** | **PASS** |

單位：torso-length units（髖居中、torso 正規化，越小越好）。null = guide 8 幀 block shuffle ×30。

## 2) 節奏、音訊、服裝、身份

| 窗 | rhythm r_best | lag | null z | 判定 | 音軌 rms r / lag | 音軌沿用 | waist red / skin | 服裝鎖 | identity f2f | 跨窗 hist / face |
|---|---|---|---|---|---|---|---|---|---|---|
| w201 | 0.5599 | −10.66f (−444 ms) | 1.36 | FAIL | 0.9999 / 0 | PASS | 0.610 / 0.226 | **PASS** | 0.7840 | — |
| w202 | 0.0152 | −12.0f (−500 ms) | −1.33 | FAIL | 0.9994 / 0 | PASS | 0.794 / 0.112 | **PASS** | 0.8107 | — |
| w203 | −0.0064 | +4.21f | −0.74 | FAIL | 0.9999 / 0 | PASS | 0.746 / 0.123 | **PASS** | 0.8836 | — |
| 三窗 | — | — | — | — | — | — | — | — | — | **0.8611 / 0.8964**（cross_window_hist / face；pass=false，門檻 0.90） |

## 3) 1–10 評分（每窗 6 幀 f0/24/48/73/98/123；圖 `r04_w04_identity_sheet.png`）

| 窗 | 1–10 建議（QC，依下方規則） | 1–10 定稿（人評） | 主要扣分理由 |
|---|---|---|---|
| w201 | **8.0** | ____ | 節奏不同步（−1.5）；gen→clip 絕對值超標但相對地板僅 0.81（−0.5） |
| w202 | **7.5** | ____ | 節奏不同步（−1.5）；ratio 1.088 >1（−0.5）；p95 0.71（−0.5） |
| w203 | **7.5** | ____ | 節奏不同步（−1.5）；gen→guide med 0.2125 >0.15（−0.5）；p95 0.96（−0.5） |

評分規則（固定，避免主觀漂移）：滿分 10；rhythm FAIL −1.5；gen→clip 絕對門檻 FAIL 但 vs 天花板 PASS −0.5（ratio >1.0 再 −0.5）；服裝鎖 FAIL −3；identity f2f <0.80 −1（<0.70 −2）；gen→guide med >0.15 −0.5；p95 >0.5 −0.5。**視覺關鍵項（臉、手、服裝細節）仍以人評為準，此欄僅供對照。**

## 4) 判定摘要

- **gen→guide 姿態：三窗全 PASS**（med 0.11–0.21、z 3.65–5.34）⇒ tela 確實照 guide 的人偶動作生成。
- **gen→clip（除去取景差）：三窗 vs 天花板全 PASS**（ratio 0.81 / 1.09 / 0.82）⇒ 與原片的殘差主要來自 guide/mocap 層，不是生成器；絕對值 0.40 那欄僅留作診斷（clip 是電影剪輯：特寫、甩鏡、硬切）。
- **節奏：三窗全 FAIL**（r ≤0.56、z<2、lag −10.7f ≈ −444ms）⇒ 動作能量與原片不同步。根因在上游 **motion cleaner 把 46% / 53% / 54% 的幀插值掉**，能量被抹平；三窗的 guide-vs-clip 節奏相關同樣只有 0.52 / 0.23 / 0.09。這是 R04 目前唯一未過的實質項目。
- **音軌：三窗 rms r ≥0.9994、lag 0 ⇒ 直接沿用 clip 原音軌**。
- **服裝鎖：三窗全 PASS**（red 0.61 / 0.79 / 0.75、skin 0.23 / 0.11 / 0.12）⇒ 紅金及地長裙＋金鳳冠鎖住，沒有變兩件式。
- **身份：三窗同片 frame-to-frame hist cosine 0.78–0.88**；跨窗 hist 0.8611、face 0.8964（門檻 0.90 → 剛好不過，主要是 w201 的暖色調偏移）。

## 5) 已知限制（引用數字時請一併帶上）

1. **guide 版本**：這批 guide 是 aggressive cleaner（插值 46–54%）。lead 已改 conservative 模式，w04 若重生成 guide，**tela 需一起重渲**才可比；重渲後可望改善 rhythm 與 p95。
2. clip 與 guide 是不同攝影機（電影剪輯 vs 固定機位人偶），`gen→clip` 的絕對誤差含 0.20–0.58 的取景差，不能當硬門檻。
3. 2D pose only，上半身 9 點；背面/轉身（w201 f48、w203 後段）會抬高 p95。
4. identity 是色彩/外觀直方圖，不是臉部嵌入模型；服裝結構由 waist 探針單獨負責。

## 6) 檔案

| 檔案 | 內容 |
|---|---|
| `r04_w04_metrics.json` | 全部數字、逐幀序列、逐窗資料（無 NaN） |
| `r04_w04_report.md` | 完整報告（含 Measurability、Floor check、Costume lock、Timing chain） |
| `r04_w04_montage_compare.png` | 每窗 clip / guide / gen 各 6 幀 |
| `r04_w04_identity_sheet.png` | 每窗 6 幀置中人物裁切（1–10 評分用） |
| `r04_w04_per_frame.csv` | 逐幀誤差與能量 |
| `r04_waist_probe_w04.json` | waist 探針原始輸出（可獨立重跑） |

重跑：`cd D:\AI-Design\tela-native\rd && D:\AI-Design\mocap\env\Scripts\python.exe r13\qc\r04_w04_qc.py --mode windows`

## 附錄 — block A（wA，R03 交付候選）現況：**暫不列入本表**

| 窗 | gen→guide | vs 天花板 | 節奏 | 服裝鎖 (waist red / skin) | 狀態 |
|---|---|---|---|---|---|
| w301 | PASS（0.0836 / z 4.12，v1 guide） | PASS（ratio 0.46） | FAIL | **PASS**（0.708 / 0.168） | 等 guide v2 重渲 |
| w302 | FAIL（0.4012，v1 guide） | PASS | FAIL | **FAIL**（0.500 / 0.352，兩件式） | 重渲（prompt 加嚴） |
| w303 | FAIL（0.3014，v2 guide 交叉） | PASS（0.931） | FAIL | **FAIL（嚴重）**（0.101 / 0.820，胸衣＋裸腰） | 重渲（prompt 加嚴） |

wA 三窗的 tela 都早於 guide v2（guide v2 於 00:13:39–00:14:31 重寫），因此 gen→guide 只能當趨勢；
guide v2 量測（cleaner 插值 w301 0.540→0.282、w302 0.726→0.307、w303 0.452；clip→guide 全片地板
w301 0.583(n14)→**0.445(n21)**、w302 0.539(n25)→**0.498(n17)**、w303 →0.533(n16)）顯示
**w301 值得重渲（地板 −24%、可用幀 40→49、guide 偵測 0.44→0.57）、w302 的 usable-frame 地板反而變差
（0.60→0.729，可用幀姿態更歪）、w303 服裝已壞（waist red 0.101 / skin 0.820）**。
詳細：`r04_wA_report.md`、`r04_wA_preflight.md`、`r04_wA_guide_preflight.{json,png}`、`r04_waist_probe_wA.json`。
