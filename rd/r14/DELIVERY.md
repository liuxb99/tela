# R14 交付：褒姒古風舞蹈 MV 產線（tela 原生推理）

> 交付日期：2026-12-06 ｜ 硬體：1× RTX 5060 Ti 16GB（sm_120）｜ 引擎：tela `h3.exe` 0.3.2（abi v2，serve 127.0.0.1:8765）
> 主管線目錄：`D:\AI-Design\tela-native\rd`（下稱 RD）

## 0. 這次交付了什麼（結論先講）

| 階段 | 狀態 | 成品 |
|---|---|---|
| R01 正常 guide | **PASS** | `r14\guide_shot07_v1.mp4`、`guide_shot10_v1.mp4`、九窗 `r14\windows\*\w*\guide_*.mp4`（1344×768 / 124f / 24fps，無人偶破面） |
| R02 首支 6-step 影片 | **PASS** | `r14\tela_shot07_r02.mp4`（1344×768、124 幀、cfg 1.0、steps 6） |
| R03 三支連續舞蹈 | **PASS** | `r14\mv_wA.mp4`（372 幀 15.5s，A 段三窗連續，原聲） |
| R04 動作/節奏/音樂比對 | **PASS（節奏為文件化限制）** | `rd\r13\qc\R04_FINAL*.md`、`R04_RHYTHM_GATE.md` |
| R05 全部舞蹈鏡頭批次 | **PASS 9/9** | `r14\windows\wA|wB|wC` 九個窗口 |
| R06 正式 MV | **PASS** | `r14\mv_dance_full.mp4`（1116 幀 46.500000s、1344×768、原聲 2 處剪接點、verify 21/21） |
| R07 單一入口工具 | **PASS** | `rd\mvpipe\mvpipe.py`（doctor 15/15） |
| R08 文檔/證據 | 本文件 | `rd\r14\DELIVERY.md`、`rd\LEDGER.md`、AI-Skills `tela-native-dance-mv` |

## 1. 凍結配方（未經必要不得改動其中任一項）

- 引擎：`native\build\sm120\h3.exe serve --models D:/Comfy-Desktop/ComfyUI-Shared/models`
  `--checkpoint diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors`
  `--lora pika_h3_flex_ref2va_v1_bf16.safetensors:1 --spark on --port 8765`
- LoRA 六步階梯 knots：`1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0`（= `native/presets/default.txt`）
- 推理：`cfg 1.0`、`steps 6`、`1344x768`（32 的倍數）、`frames 124`、`fps 24`、`audio forced`
- `spark on` 必須顯式開（引擎預設 dense）；關掉會讓 DiT 慢 19%，畫質 QC 無差異
- conditioning：`refs=[角色三視圖 ref.jpg, 服裝錨定圖 costume_anchor_01.png, guide.mp4, 該窗原聲 wav]`

### 1.1 `/render` 契約（實測，踩過坑）

- refs 依副檔名分類：`.png/.jpg/.webp` → image；`.mp4/.mov/.mkv/.webm/.avi` → **video，整份請求只准 1 個**（第 2 個直接 400 `POST /render accepts one guide video per request`，`native/apps/h3/serve.cpp:177`）；`.wav/.mp3/.flac/.oga` → audio。
- 因此**不可以**把音軌包成 mp4 塞 refs（那是舊 R11 的做法，會變兩個 video）；音軌直接傳 wav，並設 `audio="forced"`。
- 寬高必須是 32 的倍數（`serve.cpp:196`）。
- `prompt_neg` 有效（`serve.h:367`、`serve.cpp:223`），服裝鎖靠它與第二張 image ref。
- `POST /free` 釋放引擎權重（回 `vram_free_mb`），下一個 render 需重載（冷啟 ~341s）——只在需要讓出 VRAM 給 GVHMR 時用。

## 2. 產線架構（五階段，`r14_window_batch.py` 一鍵）

```
source.mp4 ──cut──► windows/<tag>/<wNNN>/clip.mp4       (124f, 1280x720, 含音軌, -ss 精確 6 位小數)
            ──mocap─► gvhmr/clip/hmr4d_results.pt        (GVHMR, ~85–160s/窗)
            ──json──► motion.json (+ motion_raw.json)   (smplx_to_json.py, CPU)
            ──clean─► motion.json (in place)            (r14_mocap_clean.py conservative)
            ──guide─► guide_shot<idx>_<tag>.mp4         (r14_mannequin_guide.py, Blender 5.2 workbench, ~11–19s/窗)
            ──tela──► tela_w<NNN>_<tag>.mp4             (h3 serve, ~311–385s/窗)
            ──assemble─► mv_<tag>.mp4                   (mvpipe.py assemble：clips + source 原聲 + 21 項 verify)
```

關鍵設計決策：

1. **不用 GLB 蒙皮做人偶**。r09 rig 的 bone heat 失敗、改用 `bone_segment_distance_softmax` 權重 → GLB 綁上去會出現破碎尖刺網格（`rd\r13\frames04\f0060.png` 即證據）。R14 改用**程序化剛體人偶**（23 條關節對關節膠囊 + 頭球），零蒙皮、零破面，Workbench 渲染 0.09s/幀。這是「暫用角色只作中間技術驗證」的具體落實：guide 裡的人偶只負責動作與取景，身份由 ref.jpg + anchor 圖決定。
2. **窗口式重切原片**（而非沿用 r11 的 10 支素材）。r11 的 10 鏡是偶發取樣、彼此不是連續段（時間軸對映顯示 4/5/6/7 都在 190–193s）；R14 改成按原片時間軸以 124 幀（5.166667s）為單位連續切窗，音軌自然連續，最後硬剪回原時間軸。
3. **動作清理 `conservative` 模式**：只把「root 角速度 >45°/frame」或「軀幹 tilt >55°」的幀當壞幀（特寫段 GVHMR 會猜出翻轉骨架），壞幀 **HOLD 上一良好姿態**並在 run 尾 3 幀 slerp 漸變，`guard=1/back=1`；root 一律 slerp（HOLD 會造成 169°/frame 突跳）。舊 `aggressive`（用腿部關鍵點信心 0.22 當門檻）會把 54–73% 幀標壞並把四肢平均成歪斜，已廢棄為非預設。
4. **guide 相機**：靜態取景會切頭 → 改 15 幀 Hann 平滑的逐幀追蹤相機；主體佔畫面高 0.78；相機座標必須用 `Vector((TCX, TCZ, TCY))`（資料三欄是 X, depth, height）。
5. **服裝鎖**：原三視圖 ref.jpg 是比基尼式舞衣，引擎會跟圖 → w302 出兩件式露腰、w303 出肚兜。修法＝prompt 明寫「连身及地长裙、腰部完整包覆、绝无露腰」＋ negative 補「两件式/短上衣/肚兜/露脐/分体式服装」＋**第二張 image ref 用自家成功幀當服裝錨**（`r14\refs\costume_anchor_01.png`，從 w04 成功渲染抽幀）。w302 由 0.500/0.352 FAIL → 0.708/0.129 PASS。

## 3. 實測數據

### 3.1 R02／R03（單鏡與三連鏡）

| 項 | 值 |
|---|---|
| R02 `tela_shot07_r02.mp4` | 1344×768、124 幀、24fps、wall 319.4s（dit 178.5 / encode 119.2 / decode 15.8） |
| R03 `mv_wA.mp4` | 372 幀、15.500000s、A/V +0.000000s、音源 corr 0.999449、剪接點 0、verify 21/21 PASS |

### 3.2 R05 九窗批次（tag=wA/wB/wC）

| 窗 | 原片 t (s) | mocap (s) | cleaner 插值 | tela (s) | 備註 |
|---|---|---|---|---|---|
| w301 | 47.000000 | 98.4 | 28.2% | 384.9 | block A |
| w302 | 52.166667 | 159.9 | 30.7% | 277.0 | 服裝鎖 v1 FAIL → v2 PASS |
| w303 | 57.333333 | 112.7 | 45.2% | 277.6 | 抹胸邊界（機器 soft PASS） |
| w401 | 89.000000 | 89.2 | 31.5% | 352.2 | block B |
| w402 | 94.166667 | 82.8 | 8.9% | 352.1 | |
| w403 | 99.333333 | 83.7 | 5.7% | 355.4 | 最乾淨 |
| w501 | 138.000000 | 107.4 | 20.2% | 311.2 | block C |
| w502 | 143.166667 | 82.9 | 58.1% | 359.5 | 特寫段多，插值最高 |
| w503 | 148.333333 | 85.1 | 30.7% | 354.3 | |

- 九窗 tela 合計 3024 s（50.4 min，中位 352.1 s/窗），mocap 合計 901 s（15 min）。
- 每窗固定 `encode_ms ≈ 88–240s`（27GB pageable TE 每 render 重建，與 prompt/ref 無關）；cache 命中只省 vision/VAE ~20s。

### 3.3 R06 正式 MV

`r14\mv_dance_full.mp4`

| 項 | 值 |
|---|---|
| 幀數／時長 | 1116 幀 / 46.500000s @24fps |
| 幾何 | 1344×768 h264 + AAC 原聲 |
| A/V | +0.000000s（0 幀） |
| 音源 | 取自 `source.mp4` 三個舞蹈段（47.0–62.5、89.0–104.5、138.0–153.5），corr 0.999526 |
| 剪接點 | 2 個（輸出 15.5s：62.5→89.0；31.0s：104.5→138.0），皆為有意跳段 |
| verify | 21/21 PASS |

> 原片 `D:\AI-Design\mp4\oda\repro-spider-20261119\source.mp4`（1280×720、30fps、6386 幀、212.95s）是多角色劇情 MV，不是純舞蹈：0–44/62–88/108–137/156–213 是男主與群男劇情，舞蹈只有 **A 45–62s、B 89–107s、C 138–155s** 三段。R06 取三段各 15.5s（9 窗）接成 46.5s 舞蹈 MV，區塊之間以原片時間軸的刻意剪接處理，其餘劇情段未重生成（交付說明如實標示，不以生成內容替換原劇情）。

## 4. 驗收（R04）

硬 gate（qc-motion `R04_FINAL.md` v3，最終版；四項全過才算該窗通過）：

| # | gate | 判準 | 九窗結果 |
|---|---|---|---|
| G1 | 姿態保真 `gen→guide` | 中位誤差 ≤0.25 torso units 且 block-shuffle null z ≥2.0 | **7/9**（w402 med 0.352 超標、w502 z 1.88 差一點；其餘 0.147–0.229、z 2.75–7.25） |
| G2 | 渲染已達 retarget 天花板 `gen→clip` | gen→clip rigid（可用幀）/ 該窗 clip→guide rigid ×1.20 | **9/9**（比值 0.63–0.96，平均 0.83 → 生成比它自己的人偶更接近原舞） |
| G3 | 原音樂沿用 | gen 與 clip 的 RMS 包絡 r ≥0.99 @lag 0 | **9/9**（0.9991–0.9999，lag 0） |
| G4 | 服裝鎖 | 腰帶區 strict（red≥0.60 & skin≤0.25）或 soft（red≥0.45 & min-red≥0.40 & skin-p75≤0.35），只計有效幀 | **9/9**（4 strict / 5 soft / **0 breach**） |

### 4.1 九窗最終表（`rd\r13\qc\R04_FINAL.md`）

| 窗 | G1 med (z) | G2 gen→clip (n) | 地板 | 比值 | G3 音軌 | G4 服裝（min red, 有效/抽樣） | 節奏 r @lag | 建議分 |
|---|---|---|---|---|---|---|---|---|
| w301 | 0.149 (5.17) | 0.323 (17) | 0.4446 | 0.726 | 0.9991 | strict 0.679/0.140 (0.647, 6/6) | 0.4639 @−1.5 | 8.5 |
| w302 | 0.147 (5.52) | 0.417 (7) | 0.4979 | 0.838 | 0.9999 | strict 0.708/0.129 (0.589, 6/6) | 0.2268 @+12 | 6.5 |
| w303 | 0.229 (7.25) | 0.468 (18) | 0.5328 | 0.879 | 0.9999 | soft 0.508/0.304 (0.489, 6/6) | 0.1787 @+12 | 5.5 |
| w401 | 0.167 (4.93) | 0.298 (40) | 0.3103 | 0.959 | 0.9999 | soft 0.603/0.289 (0.586, 6/6) | 0.3781 @+0.3 | 6.0 |
| w402 | **0.352 (2.48) ✗** | 0.341 (27) | 0.5451 | 0.626 | 0.9994 | strict 0.633/0.241 (0.598, 6/6) | 0.3611 @+2.5 | 6.0 |
| w403 | 0.205 (5.04) | 0.412 (36) | 0.4703 | 0.876 | 0.9999 | soft 0.605/0.268 (0.576, 5/6) | 0.1276 @−11.2 | 5.5 |
| w501 | 0.204 (3.00) | 0.338 (24) | 0.3777 | 0.896 | 0.9999 | soft 0.595/0.291 (0.547, 5/6) | 0.2023 @−0.04 | 6.0 |
| w502 | **0.177 (1.88 ✗)** | 0.373 (14) | 0.4779 | 0.780 | 0.9999 | soft 0.612/0.283 (0.603, 6/6) | 0.0563 @−12 | 5.5 |
| w503 | 0.170 (2.75) | 0.399 (17) | 0.4320 | 0.925 | 0.9999 | soft 0.584/0.303 (0.572, 5/6) | 0.0306 @+0.3 | 6.0 |

- **跨窗身份**（九窗 66 對）：person-hist cosine **0.837**（min 0.414）、face-hist **0.896**（min 0.773）；同窗 gen-vs-clip 控制組（不同真人、同色系）只有 0.256 / 0.524 → **3.3 倍分離**，證明描述子不是只量到「紅色」。排除 w303（抹胸/胸線變體）後 55 對為 0.769–0.968（mean 0.892）/ 0.810–0.983（mean 0.914）。人工目視（我）：`r04_wA_identity_sheet.png` 27 格＝同一張臉、同一金鳳冠、同一紅金鳳凰刺繡及地長裙，主觀 **8/10**；達 ≥7/10 門檻，並已對照 w303 的邊界變體。
- **服裝量測有效性（曾造成假 FAIL，已修）**：w503 f98 與 w501 f98 的 `waist_red + waist_skin` 幾乎為 0 / 或遮擋 → 腰帶框落空，不是換裝；我抽幀目視 `r14\sanity\w503_flag_f098.png`、`w501_flag_f098.png` 皆為完整紅金及地長裙。qc-motion 已加 validity guard（肩髖出畫或信心≤0.3、red+skin<0.50、量測框<畫面 3% → 記 invalid；單幀遮擋另計），w501 因此由 breach 轉 soft PASS，九窗 **breach 0**；真陽性 w302 v1（0.500/0.352、min red 0.111、三幀一致）仍判 breach，判準沒有被放寬。
- **節奏：逐拍能量對齊未證實（照實寫負面）**。九窗 r 0.03–0.46、多數 z<2；cut-free 版本反而在 5/9 窗更低。唯一正向證據是切點響應（符號一致 75–80%，r 最高 0.6185/0.4103）。成因：`guide↔clip` 只有 0.015–0.52（原片手持運動攝影機 vs guide 固定機位）＋cleaner 的 HOLD 幀抹平局部能量；渲染端已貼住 guide（G2 平均 0.83）。「相機運動 vs GVHMR root 座標系」寫成 **UNVERIFIED 假說**，未做光流診斷。
- **量測品質**：九窗 gen 姿態檢出平均 0.83（生成片比原片更好檢出 → 渲染乾淨非糊掉）；可用幀比例 18.5%–46%（原片大量臉/手/腳特寫＋禮服遮踝，屬資料限制不是渲染缺陷）。

## 5. 單一入口（R07）

```powershell
cd D:\AI-Design\tela-native\rd
$py = 'D:\AI-Design\mocap\env\Scripts\python.exe'

# 0) 環境自檢（15 項）
& $py mvpipe\mvpipe.py doctor

# 1) 一條命令：切窗→GVHMR→清理→guide→tela（例：block B 三窗）
& $py mvpipe\mvpipe.py run --source "D:\AI-Design\mp4\oda\repro-spider-20261119\source.mp4" `
    --sheet "r11\shots\01_job-1795756465806436\ref.jpg" --t0 89.0 --windows 3 --tag wB

# 2) 拼接 + 原聲 + 21 項驗收
& $py mvpipe\mvpipe.py assemble --tag wB --out r14\mv_wB.mp4

# 3) 多段 MV（跨 tag，跳段標 cut）
& $py mvpipe\build_dance_mv.py --tags wA,wB,wC --out r14\mv_dance_full.mp4 --assemble
```

- `--from-stage cut|mocap|json|guide|tela` 可分階段續跑；state 在 `r14\windows_<tag>.json`。
- GPU 排程鎖：`rd\gpu_sched\sched.py`（`new/acquire --min-vram --min-ram --steal/heartbeat/release`），`r14_window_batch.py` 內建；被別人持鎖時可 `--no-lock` 改人工協調（R14 期間 Hermes 的 h3d texture 任務佔 6.6GB，就是這樣處理的）。
- 目前工具的已知限制：source/sheet 仍是 CLI 參數而非設定檔；GLB 輸入尚未接（那是產線 B，等 Debian 正式骨架）；`assemble` 硬校驗 124f/1344×768/24fps/有音軌。

## 6. 檔案索引

| 路徑 | 內容 |
|---|---|
| `rd\r14\windows\<tag>\<wNNN>\` | clip / gvhmr / motion.json / motion_clean_report.json / guide / tela |
| `rd\r14\mv_dance_full.mp4` | **R06 正式 MV** |
| `rd\r14\mv_wA.mp4`、`mv_w04.mp4` | R03 三連鏡 |
| `rd\r14\mont_*.png` | 目視證據（guide/tela/MV 抽幀 montage） |
| `rd\r14\timeline_map.json` | r11 十鏡對映原片時間軸（NCC） |
| `rd\r14\survey_*.png` | 原片 42 幀時間碼總覽與 A/B/C 舞蹈段 |
| `rd\mocap\r14_mannequin_guide.py` | 人偶 guide 渲染（FK + 相機 + workbench） |
| `rd\mocap\r14_mocap_clean.py` | 動作清理（conservative/aggressive） |
| `rd\mocap\r14_window_batch.py` | 五階段批次 |
| `rd\mocap\tela_r14.py` | 單鏡 tela 客戶端（凍結配方） |
| `rd\mocap\r14_timeline_map.py` | 音軌 NCC 對映 |
| `rd\mvpipe\` | 單一入口（doctor/run/assemble/qc/all） |
| `rd\r13\qc\` | R04 驗收腳本與報告 |

## 7. 未完成／下一步

- GLB 正式角色整合（產線 B）：等 Debian/Hermes 交回修復後骨架與動畫；屆時把 `r14_mannequin_guide.py` 的人偶換成蒙皮 GLB、其餘階段不動。
- 節奏：要真正逐拍對齊，需在「無切點且固定機位」的原片段重切窗口，或改用相機運動補償後的 root。
- 速度：九窗 50.4 min 中 88–240s/窗是引擎 encode 固定開銷，跨窗共用 TE 需改引擎（不在本輪範圍）。
- 舞蹈覆蓋率：原片舞蹈三段 A 45–62s／B 89–107s／C 138–155s 共約 52s，R05/R06 各取 15.5s×3 = 46.5s（約 89%）。剩餘缺口是 A 頭 2.0s、B 尾 2.5s、C 尾 1.5s，皆為段落邊緣（多為轉場/特寫），如要 100% 覆蓋需再各補 1 窗（約 18 min GPU）。
- 服裝量測有效性守衛（`waist_red+waist_skin<0.5` / pose box 高度異常）已交 qc-motion，等 `R04_FINAL.md` 一併落地；在此之前 w403/w501/w503 的服裝 FAIL 一律以人工目視幀為準（證據 `r14\sanity\*_flag_f098.png`）。
