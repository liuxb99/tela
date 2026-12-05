# R14 產線實測證據（DeepSeek 側）

引擎：h3.exe 0.3.2 abi v2 常駐 serve 127.0.0.1:8765，凍結配方 = ref2va int8_convrot DiT + pika_h3_flex_ref2va_v1_bf16 LoRA:1 + flex6 knots + spark on，cfg 1.0 / steps 6。

## R01 正常 guide MP4（無破面、尖刺、異常骨架）— 達標

根因與修法（r13 全壞 → r14 可用）：

| # | 缺陷 | 根因 | 修法 |
|---|---|---|---|
| 1 | 整具骨架塌成一點 | FK 位移用 `rest_head[n]-rest_tail[parent]`＋乘 `rotT[parent]`；本 rig 子骨 head == 父骨 tail（位移恆 0），且 rotT 已含 rest_rot（重複旋轉） | `headT[n] = headT[p] + delta_p @ (rest_head[n]-rest_head[p])`，`delta = qg_t@inv(qg_t[0])` |
| 2 | 身高只有 ~1.0m | rig 的 `pelvis` 是 1.0m 假 root（head [0,0,0] / tail [0,0,1]），子骨不在 tail 上 | 忽略 pelvis tail，改用 hips 實際座標 |
| 3 | 人物出框 | 相機硬編 (2.6,-3.2,0.95) | 全片點雲 1–99% 百分位 bbox → hfov/vfov（50mm/36mm）→ dist=max(need)×1.10，look_at bbox 中心 |
| 4 | 破面/尖刺/貼圖消失 | 62k 頂點 GLB 綁 r09 rig，權重 = bone_segment_distance_softmax，heat 求解失敗（`auto_ok:false`） | 產線 A 改「剛體分段人偶」：23 條關節對關節膠囊 + 頭球，零蒙皮 |

腳本：`rd/mocap/r14_mannequin_guide.py`（330 行，Workbench 8xAA，1344×768 每幀 ~0.08s，124 幀 11.0–11.8s）

實測輸出：

| 檔 | 解析度 | 幀 | fps | 時長 | 目視 |
|---|---|---|---|---|---|
| r14/guide_shot03_v1.mp4 | 1344×768 | 107 | 24 | 4.459s | 乾淨人偶、雙臂平舉、屈膝、貼地有影 |
| r14/guide_shot07_v1.mp4 | 1344×768 | 124 | 24 | 5.167s | 連續人形、關節相連、無斷裂 |
| r14/guide_shot10_v1.mp4 | 1344×768 | 124 | 24 | 5.167s | 同上 |

montage：`r14/montage_guide03_v1.png`、`montage_guide07_v1.png`、`montage_guide10_v1.png`（每片 6 幀）。

## R02 首支 1344×768 / 124 幀 / 6-step 影片 — 達標

`rd/r14/tela_shot07_r02.mp4`：1344×768、124 幀、24fps、5.167s、含音軌（32kHz）。
耗時：wall 319.4s（dit 178.5s / encode 119.2s / decode 15.8s），cache_hit false。
目視：褒姒（紅金長裙 + 金鳳冠）於宮殿紅毯舞蹈、全身入鏡、姿態對應人偶、身份穩定。

契約修正（本輪關鍵 bug）：serve 只接受 **1 個 video ref**（`serve.cpp:177`），refs 依副檔名分類（image/video/audio）。舊 R11「guide.wav 包成 aac mp4」在此 abi 必然 400。正解 `refs=[角色圖, guide.mp4, guide.wav]` + `audio:"forced"`。

## 原版舞蹈與時間軸

- 原片：`D:\AI-Design\mp4\oda\repro-spider-20261119\source.mp4`（1280×720、30fps、6386 幀、212.950s、AAC 44.1k 2ch）＝ bilibili「曼珠沙華旋舞」原 MV。
- `rd/mocap/r14_timeline_map.py`（NCC 音訊對映）→ `rd/r14/timeline_map.json`：r11 各鏡落點 34.1 / 42.3 / 59.2 / 190.4 / 190.4 / 192.4 / 192.7 / 208.4s，score 20.9–29.7。
- 結論：r11 十鏡不是連續段（4/5/6/7 落點幾乎同一瞬間），不能直接拼成「連續三支」→ 改用**原片時間軸窗口**產線。

## 窗口產線 `rd/mocap/r14_window_batch.py`

每窗口固定 124 幀 @24fps（5.1667s），5 階段可 resume（`--from-stage`）：

1. cut：source.mp4 取 [t, t+5.1667] → 1280×720 124 幀 h264 + 原音軌
2. mocap：gvhmr.exe demo（實測 106.3s/窗口，可與 serve 並存，VRAM 15.0/16.3GB 未 OOM）
3. json：smplx_to_json.py → motion.json（124 幀）
4. guide：r14_mannequin_guide.py --motion（11.8s/窗口）
5. tela：POST /render，refs=[角色圖, guide.mp4, window.wav]，audio=forced，cfg 1.0 / steps 6 / 1344×768 / frames=124，seed=700000000000000+idx

GPU 排程：整批持 `rd/gpu_sched/sched.py` 鎖（new → acquire --steal → heartbeat 60s → release）；狀態 `rd/r14/windows_<tag>.json`。

## 服裝鎖定（身份/服裝一致性）

角色設定圖 `rd/r11/shots/01_job-1795756465806436/ref.jpg`（1280×853 三視圖）實為紅金比基尼式舞衣，引擎跟圖導致跨鏡服裝漂移（s7 長裙 vs s3/s10 兩件式）。
決策：鎖「紅色金紋及地長裙、抹胸交領、金鳳冠、廣袖紅紗飄帶」造型，並以 prompt_neg 排除比基尼/短裙/露腰/多肢/水印。
原 r11 manifest 的 prompt 為露骨內容 → 本產線一律改寫為非露骨古風舞蹈描述，只取動作資料。

視覺模型隔離：本機大模型與產線互不干擾（GUI 走 8080 代理，未修改 Mac Strata 8080 設定）。

## R01/R03 guide 相機與動作清理（2026-12-05 23:30）

三輪目視回饋修出的四個缺陷（全部已修，證據在 r14\mont_guide_w201_v*、r14\mont_guide_201_203_v7.png）：

| # | 缺陷 | 根因 | 修法 |
|---|------|------|------|
| 1 | guide 上下顛倒、身體翻 180° | GVHMR 在特寫段輸出 tilt 176.7°、root 角速度 127°/frame | r14_mocap_clean.py 加 root yaw-only 重建（tilt>55° 或 |Δyaw|>40° 判壞→yaw 內插→純 yaw quat） |
| 2 | 修完仍有一處 110° 突跳 | root_q_yaw 是 (F,4)，被逐關節 interp_quat 當成 4 個純量關節做 slerp | 必需 interp_quat(root_q_yaw[:, None, :])[:, 0, :]；修後 post_root_rate 105.8°→28.8° |
| 3 | 整個人飛出畫面（左右上下漂） | root_t 是相機空間估計，切特寫時尺度突變（單窗內 root 高度 1.22→2.42 m、瞬時跳 0.53 m/幀） | root 位移健壯化：7 幀中位濾波→Hann 低通→高度夾在 ±12 cm→速度上限 0.045 m/幀→殘差夾 ±5 cm。跳變 0.53→0.125 m/幀 |
| 4 | 靜態 median 取景把頭切掉、人物只佔 39% 高 | 靜態相機無法容納舞者位移；全片 1–99% bbox 被離群值撐大 | 平滑追蹤相機（15 幀 Hann）+ 固定深度 + 主體佔 78% 畫面高；相機軸序必須是 (X, depth, height)，寫成 (X, height, depth) 會讓相機貼地只拍到腳 |

相機參數實測（w04 三窗）：dist 4.73/4.80/4.55，vfov 23.2°，target 高度 0.98/0.96/0.83 m，人偶 1.46–1.54 m 高、每幀渲染 0.09 s、124 幀 11 s。

## R03 三支連續舞蹈 + R06 MV 段（w04，2026-12-05 23:50）

設定：source.mp4 t=89.000000/94.166667/99.333333 三個嚴格連續 5.166667s 窗口，各 124 幀；凍結配方 cfg 1.0 / 6 steps / 1344×768 / flex6 LoRA / int8_convrot DiT / spark on；refs=[褒姒三視圖, 人偶 guide, 窗口原聲(32k)]，audio=forced。

| 窗口 | index | tackle wall | 幾何 | 檔案 |
|------|-------|-------------|------|------|
| w201 | t=89.000000 | 399.5 s | 124f/1344×768/5.167s/有音軌 | r14\windows\w04\w201\tela_w201_w04.mp4 (3,122,906 B) |
| w202 | t=94.166667 | 329.9 s | 同上 | r14\windows\w04\w202\tela_w202_w04.mp4 |
| w203 | t=99.333333 | 379.8 s | 同上 | r14\windows\w04\w203\tela_w203_w04.mp4 |

**服裝鎖定成功**：三窗共 18 幀抽樣目視，紅金及地長裙 + 金鳳刺繡 + 金鳳冠 + 廣袖紅紗飄帶，每一格一致；未再出現先前的兩件式/比基尼漂移。光影為暖調宮殿燭光，與原片氛圍一致。
**動作保真（qc-motion 量測）**：gen→guide 姿態 med 0.1383 / rigid 0.1261 / 角度 10.5° / null 0.2206 / z 5.34 → PASS（w202 med 0.1269 z 5.18 亦 PASS）。**音軌**：與窗口 clip 同軌 r=0.9999 lag 0 → PASS。
**MV 段**：r14\mv_w04.mp4 = 372 幀 15.500000s、1344×768、AAC 原聲、A/V +0.000000s、音源 corr 0.999461、剪接點 0、verify 21/21 PASS（mvpipe assemble）。

已知限制：w04 取自剪接密集段（15.5s 內 6 個硬切），cleaner 插值 46–54%，動作幅度被抹平；R03 正式交付改用 block A（t=47.000/52.167/57.333，硬切 0–1）。

## R03 正式交付（block A，tag=wA，2026-12-06 00:35）

三窗 t=47.000000 / 52.166667 / 57.333333（原版 MV 45–62s 舞蹈段 A，全身比例最高段之一），
124 帧/窗，1344x768，24fps，6-step + Pika H3 Flex LoRA + int8_convrot + cfg 1.0。

| 窗 | t (s) | wall (s) | gen→guide rigid | null z | vs 天花板 ratio | 音轨 corr | waist red/skin | 目視 |
|---|---|---|---|---|---|---|---|---|
| w301 | 47.000000 | 384.9 | 0.1315 | 5.17 PASS | 0.726 PASS | 0.9999 PASS | 0.679/0.140 PASS | 8.0 |
| w302 | 52.166667 | 277.0 | 0.1158 | 4.61 PASS | 0.838 PASS | 0.9999 PASS | 0.708/0.129 PASS | 7.5 |
| w303 | 57.333333 | 277.6 | 待 qc | 待 qc | 待 qc | 待 qc | 0.508/0.304 邊界（目視確認服裝一致） | 7.5 |

- 服裝鎖修正（兩招）：① prompt 明寫「连身及地长裙、腰部完整包覆、绝无露腰、不可两件式」＋ negative 擴充（两件式/短上衣/肚兜/露脐/分体式服装）② 新增第二張 image ref `r14/refs/costume_anchor_01.png`（自家 w04 成功幀的紅金及地長裙造型）釘住裙型。引擎限制「只准 1 個 video ref，image 不限」，故 refs=[SHEET, ANCHOR, guide.mp4, audio.wav]。
- w302 由 0.500/0.352 FAIL → 0.708/0.129 PASS，證明 prompt+anchor 有效。
- MV 段：`python mvpipe\mvpipe.py assemble --tag wA --out r14\mv_wA.mp4` → 372 幀、15.500000s、1344x768、AAC 原聲（source 47.0–62.5s）、A/V +0.000000s、音源 corr 0.999449、剪接點 0、verify **21/21 PASS**、9,632,103 B。
- 節奏殘留缺口：三窗 rhythm r ≤0.56（w301 v1 0.32→v2 0.46 隨 cleaner 插值 54%→28% 改善），根因是 cleaner HOLD 插值抹平動作能量，非 tela。已列 R04 附錄。
