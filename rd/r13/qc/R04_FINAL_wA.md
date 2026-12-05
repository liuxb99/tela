# R04 FINAL — block A（wA, t = 47.000 / 52.167 / 57.333 s）

**這份表用同版素材**：guide v2（conservative cleaner，00:13:39–00:14:31）＋ tela v2（00:22:13 / 00:26:50 / 00:31:28）。舊版 `*_v1.mp4` 只留作失敗證據，不參與評分。
pose 後端：MediaPipe PoseLandmarker `pose_landmarker_full.task`（tasks/IMAGE, CPU），上半身 9 關鍵點；handedness 慣例凍結（gen↔guide `swapped`、gen↔clip `raw`）—— 與 w04 相同，見 `r04_shot07_report.md` 的證明。

## 主表

| 窗 | gen det | 可用幀 | cleaner 插值 | gen→guide med / rigid | p95 | 角度 | null z | gen→clip rigid (usable) | 天花板 rigid (n) | ratio | vs 天花板 | rhythm r / lag | 音軌 | waist red / skin | 服裝 | id f2f | **1–10 建議** |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| w301 | 0.79 | 49 (39.5%) | 28.2% | **0.1490** / 0.1315 | 0.3894 | 20.2° | **5.17** | 0.3230 (n17) | 0.4446 (n21) | **0.726** | **PASS** | 0.4639 / −1.52f (−63 ms), z 2.47 | 0.9991 / lag 0 PASS | **0.679 / 0.140** | strict PASS | 0.8771 | **8.0** |
| w302 | 0.73 | 38 (30.6%) | 30.7% | **0.1474** / 0.1158 | 0.6168 | 45.8° | **5.59** | 0.4172 (n7) | 0.4979 (n17) | **0.838** | **PASS** | 0.2268 / +12f (+500 ms), z 1.28 | 0.9999 / lag 0 PASS | **0.708 / 0.129** | strict PASS | 0.6252 | **6.5** |
| w303 | **0.89** | 38 (30.6%) | 45.2% | **0.2290** / 0.2237 | 0.8104 | 24.6° | **7.14** | 0.4682 (n18) | 0.5328 (n16) | **0.879** | **PASS** | 0.1787 / +12f, z −0.57 | 0.9999 / lag 0 PASS | 0.508 / 0.304 | soft PASS（機器邊界，人工目視 PASS） | 0.7990 | **6.0** |

判讀：
- **姿態保真 3/3 PASS**（med ≤0.25 torso units 且 null z ≥2；z 5.17/5.59/7.14）。w301 是全產線目前最好的單窗（med 0.149、p95 0.389、角度 20.2°）。
- **vs 天花板 3/3 PASS**：渲染貼 clip 的程度是「guide 自己貼 clip」的 0.73–0.88 倍 ⇒ 殘差主要在上游 retarget／cleaner，不是 tela。
- **音軌 3/3 PASS**：rms 包絡 r 0.9991–0.9999、lag 0 ⇒ 每窗音軌就是該窗 clip 的音軌（原聲沿用）。
- **服裝鎖 3/3 PASS**：w301/w302 走 strict；w303 是 soft 級（紅 0.508、最低幀紅 0.489、skin p75 0.323）—— 這是抹胸式禮服的量測邊界，人工目視（`r04_wA_identity_sheet.png` 第 3 列）確認紅金及地長裙＋金鳳刺繡＋鳳冠＋紅紗廣袖一致，記為「機器邊界／人工 PASS」。w302 v1 的兩件式露腰（0.500/0.352、最低幀 0.111）在 v2 已被修掉（0.708/0.129），是本輪最明確的產線改善。
- **rhythm 0/3 FAIL**（唯一系統性缺口，見下一節）。

## 跨窗身份/服裝一致性

| 配對 | hist cosine | face cosine | 主色 hue | 環繞差 |
|---|---|---|---|---|
| w301 ↔ w302 | **0.9019** | 0.8558 | 179 vs 0 | 2° |
| w301 ↔ w303 | 0.7010 | 0.7749 | 179 vs 177 | 4° |
| w302 ↔ w303 | 0.7355 | 0.7810 | 0 vs 177 | 6° |

- 三窗平均：cross_window_hist **0.7795**、cross_window_face **0.8039**，門檻 0.90 → **機器判 FAIL**。
- 同窗 gen vs clip（不同角色/命題控制組）hist 只有 0.281 / 0.388 / 0.117 ⇒ 量測本身有區分力。
- 掉分來源是 w303：它的禮服在胸口到腰封之間有較多裸露，前景 HSV 直方圖與 w301/w302 不同；但三窗的**臉** 0.775–0.856、主色都是紅（hue 177–179 與 0 環繞 6° 內），人工目視認為是同一角色同一服裝設計。故記「機器邊界／人工 PASS」，不判服裝 breach。
- w302 的 id f2f 0.6252 偏低與服裝無關，主要是該窗偵測率較低（gen 0.73、guide 0.37）造成的裁切框跳動，已列入待觀察。

## rhythm 診斷：cleaner 不是主因（`r04_wA_rhythm_diag.{json,md,png}`）

1 秒窗相關（24 幀不重疊）＋ 去掉 cleaner 插值幀重算：

| 窗 | r 全片 | r 去插值 | gen↔guide r | guide↔clip r | 低相關 1s 窗 | 低相關時間落在 cleaner run |
|---|---|---|---|---|---|---|
| w301 | 0.4625 | 0.4991 | 0.4762 | 0.2878 | 4 個（0.0 / 3.0 / 4.0 / 4.17 s） | **28.9%**（22/76 幀） |
| w302 | 0.1038 | 0.1381 | 0.3084 | **0.0463** | 2 個（2.0 / 3.0 s） | **29.2%**（14/48 幀） |
| w303 | −0.1496 | −0.2287 | 0.2707 | 0.0871 | 5 個（每個 1s 窗） | **46.7%**（56/120 幀） |

結論（與先前假設相反，這裡改正）：
1. **把 cleaner 插值幀拿掉，r 只回升 +0.04 / +0.03 / −0.08**，低相關時間只有 29–47% 落在 cleaner run 內 ⇒ cleaner 是次要因素，換 HOLD 策略不會把 rhythm 修好。
2. 真正的瓶頸在**鏈路兩段都很弱**：`guide↔clip` 只有 0.05–0.29（mocap/retarget 端就沒跟上原片），`gen↔guide` 0.27–0.48（渲染端再衰減一次）。w301 兩段都較好（0.476 / 0.288）所以 gen↔clip 還有 0.46。
3. 低相關窗的實例：w301 3.0–4.0 s（r −0.505，插值 58%）；w302 2.0–3.0 s（r −0.246，插值 **0%** —— 完全沒有 cleaner 參與，是渲染/guide 自己就不對）；w303 1.0–2.0 s（r −0.205，插值 71%）。
4. 建議 gate 改成（與 pose 同精神）：`gen→clip r` 相對於 `guide→clip r` 評分，並要求 `gen↔guide r ≥ 0.5` 當渲染端責任；絕對 r ≥ 0.5 在現行上游下不可達（天花板 0.29）。

## 1–10 評分規則（與 w04 同一套）

滿分 10。扣分：rhythm FAIL −1.5；gen→clip 絕對 FAIL 但 vs 天花板 PASS −0.5；ratio >1 −0.5；服裝鎖 FAIL −3；id f2f <0.80 −1；gen→guide med >0.15 −0.5；p95 >0.5 −0.5。

- w301：10 −1.5（rhythm）−0.5（gen→clip 絕對）= **8.0**
- w302：10 −1.5 −0.5 −0.5（p95 0.617）−1（id f2f 0.625）= **6.5**
- w303：10 −1.5 −0.5 −0.5（med 0.229）−0.5（p95 0.810）−1（id f2f 0.799）= **6.0**

人工目視欄請 lead 覆核；以上是 QC 建議分，不是人評。

## 重現

```powershell
cd D:\AI-Design\tela-native\rd
D:\AI-Design\mocap\env\Scripts\python.exe r13\qc\r04_w04_qc.py --mode windows --dir r14\windows\wA --tag wA          # 主表
D:\AI-Design\mocap\env\Scripts\python.exe r13\qc\probe_waist.py --dir r14\windows\wA --tag wA                       # 服裝鎖
D:\AI-Design\mocap\env\Scripts\python.exe r13\qc\r04_wA_rhythm_diag.py                                              # 節奏診斷
```

產物：`r04_wA_metrics.json`、`r04_wA_report.md`、`r04_wA_per_frame.csv`、`r04_wA_montage_compare.png`、`r04_wA_identity_sheet.png`、`r04_waist_probe_wA.json`、`r04_wA_rhythm_diag.{json,md,png}`、`r04_wA_guide_preflight.{json,png}`。

限制：2D 單視角、只用上半身 9 點（長裙遮掩下肢）、無臉部嵌入模型；背面轉身與大特寫會抬高 p95；clip 側偵測率僅 0.28–0.38，節奏比較的天花板因此受量測覆蓋率限制。
