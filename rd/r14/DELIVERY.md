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

硬 gate（qc-motion `R04_FINAL*.md`）：

1. 位置保真 `gen→guide`：置中位誤差 ≤0.25 torso units 且置換檢定 z ≥2 → w04 3/3 PASS、wA 3/3 PASS。
2. `gen→clip` 剛體誤差 ≤ 該窗 guide→clip 天花板 ×1.20 → w04/wA 全 PASS（比值 0.726/0.838/0.879 表示生成幾乎完全跟住 guide，誤差不是渲染端造成）。
3. 音軌 corr >0.99 lag 0 → 全 PASS（0.9991–0.9999）。
4. 服裝 tier（紅布覆蓋 waist_red 與裸露 waist_skin）→ 除 w303 走 soft tier 外全 strict PASS，並附人工目視。

節奏：**逐拍能量對齊無法證明**（cut-free 後相關反而更低；`guide↔clip` 只有 0.10–0.36）。可證明的部分：切點響應 r 0.41–0.62、同號比例 0.75–0.80（大動作幅度突變對得上）。技術解釋（假說，未做全域光流證實）：原片舞蹈段使用運動攝影機，GVHMR 的 root 位移在相機座標系，guide 卻在固定機位世界座標渲染 → screen-space 能量包絡天生對不上。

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
