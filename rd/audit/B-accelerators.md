# tela R01 審計 — Area B：Sparse Attention 與 Caching 加速器

- 倉庫：`sfumato-ai/tela` 原生 clone，commit `b193485926da2315feffa45b3698ea5909d54d0e`
- 範圍：`native/src`（engine / plan / models / kernels）+ `docs/` + `skills/tela/SKILL.md`
- 方法：唯讀 grep + 分檔精讀；未執行建置、未執行推論。所有 benchmark 數字均為上游自報，本審計未實測（標 NOT_VERIFIED）。
- 宿主預設：RTX 5060 Ti（sm_120，Blackwell，16 GB，Windows）— 涉及架構的結論皆以 sm_120 視角標註。

---

## 1. Spark 區塊稀疏注意力（Spark-H3，arXiv 2611.24256）

文件宣稱：README.md:37（連結 arXiv 2611.24256）、README.md:67-73（「Built-In Spark `2d/20%`」）、README.md:326（Landmark-Tree block-sparse）。

### 1.1 實作位置
- 規劃層：`native/src/plan/spark.cu`（277 行）— 由 `make_attn_plan` 於每個去噪步調用，決定本步是否稀疏、每 CTA 的 top-k 預算與 warmup 斜率。
- 步級判定：`native/src/plan/make.cpp:90-94` `is_dense_step()`：三個條件任一成立即回退 dense — (a) `variant==dense`；(b) `step < warmup_steps`，而 `warmup_steps = ceil(steps × spark-warmup)`（make.cpp:104）→ **預設 warmup=0.20 表示前 20% 的去噪步完全 dense**；(c) `layout.rows < min_rows`（預設 12288）。
- 稀疏行範圍閘門：`native/src/plan/make.cpp:51-61` — 只有 video 段與「幀數>1 的 ref_img」段計為 sparse rows（spark.cu:13-16 `is_sparse`/`spark_sparse_rows`）；合法範圍 `[17×attn::tile=1088, 16×8192=131072]` rows（attn::tile=64，`kernels/attn/attn.h:13`），超出範圍時記錄 `spark_fallback=dense`（make.cpp:60-61）。規劃器端另有 `spark.cu:159-171` 的 full-budget dense 回退與警告日誌。
- 列級 warmup：`spark.cu:73-74`（`rows_before_warmup = ceil(rows×(1−warmup))`）與 `spark.cu:104-107` — 尾段 20% 的 token 列使用「放大後的 top-k（趨近 full）」，前段用基準 topk，中間線性爬升（`topk_ramp`）。即 warmup 同時保護「前 20% 步」與「後 20% 列」。
- Kernel 層：`native/src/kernels/attn/spark/`（`spark.cu`、`exact.cu`、`skirt.cu`、`reblock.cu`、`quant.cu`、`refine.cu`）— 4-warp sparse CTA（2 CTA/SM）+ 8-warp dense-sink CTA（條件列共用 K/V）、Stage-2 PV-Skip、epilogue 直接 scatter 回 engine 列序（tricks.md:177 #49）。
- Host 分派與精度：`kernels/attn/spark/exact.cu:585-600` 依環境變數 `H3_SPARK_FP8` 選 FP8 或 INT8 路徑；`H3_SPARK_FP8` 預設 **sm_89+ 為 1（FP8）、sm_86 為 0（INT8）**（docs/cli.md:337），裝置能力檢查於 `kernels/attn/common/ptx.cuh:174` `device_has_fp8()`。**RTX 5060 Ti（sm_120）預設走 FP8 MMA 路徑。**

### 1.2 CLI 旗標與預設值
`--spark on|off`（docs/cli.md:290）：預設 **on 僅來自 `native/presets/default.txt`（第 5 行 `spark=on`）**；一旦顯式給 `--checkpoint` 或 `--preset` 就跳過 default preset → 變體回到 `dense`（plan.h 預設 variant=dense；SKILL.md:63）。所有 `--spark-*` 調參鍵經 `main.cpp:112 push_engine_opt` → `engine/options.cpp:402 plan::set` → `plan/make.cpp:305`（`_`→`-` 正規化）→ make.cpp:311-325 白名單（`spark`、`spark-warmup`、`spark-min-rows`、`spark-topk`、`spark-tau`）。
- `--spark-topk`（預設 0.20，plan.h:26）
- `--spark-warmup`（預設 0.20，plan.h:27；25 步語音選單建議 0.12，README.md:152）
- `--spark-min-rows`（預設 12288，plan.h:31）
- `--spark-tau`（預設 1.0，plan.h:29）
- 環境變數：`H3_SPARK_FP8`（cli.md:337）、`H3_ATTN_PV_TAU` 預設 −11.0（dense 與 Spark 共用的 PV-skip log2 閾值，cli.md:336）、`H3_SPARK_GROUP`、`H3_REBLOCK_GROUP`（頭分組 dispatch，預設「全部頭一組」，cli.md:338-339）。無 `--spark-*` 之外的 topk-pool CLI 鍵。
- 跨步 reblock 快取：`native/src/plan/cache.cu:282-313` `ReblockCache::can_reuse()` + 下一 block 重排預取（僅 Spark 變體啟用：make.cpp:170 `variant==spark` 才建 ReblockCache；windowed 渲染會搬移/重建 reblock cache，windowed.cpp:652）。

### 1.3 架構要求
- 引擎支援 `sm_86 / sm_89 / sm_120 / sm_121`（SKILL.md:8）；attention 精度規則：`dense/sparse = fp8 on sm_89+，int8 on sm_86`（SKILL.md:62）。
- sm_90+ 沒有特殊排除 Spark 的條件；但 `dit=int4`/`vae-dec=int4` 在 sm_90+ 被拒（見 §3）。
- 注意：Spark 的 FP8 指的是 attention MMA；DiT GEMM 精度（int8/w4a8/nvfp4）與之獨立。

### 1.4 與 video / image 的互動
- 只有 `Kind::video` 段與「多於 1 幀的 `ref_img`」段列入稀疏候選（spark.cu:13-16）；單幀圖像輸出（`--frames 1`）與單幀 ref 全部留在 dense-sink。
- `min_rows=12288` 閘門使多數 stills 自動走无损 dense：tricks.md:186 #52 明言 1.5–8.09 MP stills 保持 dense SageAttention，≥12288 tokens 才啟用 Spark（例 16.15 MP ≈ 16248 tokens）。預設 6 步 0.92 MP（73f）案例 token 數低於門檻 → 實質 dense（calibration.md:67 的 E0 閘案例即 dense）。
- 影片：多幀影片段 + 音訊/條件段在範圍內（1088–131072 sparse rows）才 Spark；過短（<1088 sparse rows）或極長（>131072）自動 dense 並記錄 fallback 日誌。

---

## 2. TeaCache 步快取（arXiv 2411.19108）

文件宣稱：README.md:37、README.md:152（25 步 Euler 跳 8–9/25 步、51/51 詞完整 — NOT_VERIFIED，上游自報）、tricks.md:205 #57、docs/cli.md:293、SKILL.md:121-122、316-317。

### 2.1 實作位置
- 執行器：`native/src/models/dit/sampler.cpp:337-373` `StepCacheRunner`（init 350-369、should_skip 371-373）+ `:741-743` 主去噪迴圈的 skip 分支 + `:414-422` 每步日誌（`mode=tea action=skip rel_l1=... thresh=...`）。快取的是上一步的去噪輸出 `x0`（device buffer `step_cache.prev_denoised`；taylor 另有 `prev2`），跳過步直接把上次結果乘外插權重回用（`make.cpp:146-150` 的 `w1=1+α, w2=−α` 混合）。
- 判跳邏輯：`native/src/plan/make.cpp:152-166` `should_skip_step()`（宣告 plan.h:82）：
  - `steps < 5`：**永不跳**（make.cpp:154）。
  - `steps ≥ 12`：保護帶 `warmup = round(0.24×steps)`、`cooldown = round(0.20×steps)`，連續跳上限 2；**video 與 audio 兩條 rel_l1 分別都要 ≤ 閾值**（make.cpp:157-160）。
  - `5 ≤ steps < 12`（含預設 6 步蒸餾階梯）：僅 `step ∈ [3, steps−2]` 候選、`consec_skips > 0` 即封殺 → **全程最多跳 1 步**；tea 用單一 rel_l1（make.cpp:162-163），taylor 僅在 `step == steps−2` 一步（make.cpp:164）。
- 音訊度量：`sampler.cpp:366-370` — 有音訊列（非音訊強制關閉）時 `active_floats = 全部（video+audio）`，即 5–11 步分支的 rel_l1 是音訊+影片混合值；≥12 步才拆兩道獨立門（audio 第二門只在 ≥12 分支生效）。
- 模式解析：`make.cpp:329-345` 接受 `off|reuse|tea|taylor|reuse+tea|reuse+taylor`（後两者自動開自適應 reuse，make.cpp:337-342）。
- 與 PCRG 的隱式互動：`--ref-tokens pcrg` 時若未顯式調 reuse，引擎自動啟用**整模型 50 block 全快取**的 reuse 模式（engine.cpp:233-239）。

### 2.2 校準/驗證的步數
- 文件層面的 TeaCache 數字幾乎全在 **25 步 Euler**：README.md:152（thresh 0.30、跳 8–9 步）、docs/cli.md:293（「25 步 Euler 請用 --step-cache-thresh 0.30」）、calibration.md:236（選單 0.30）。預設值是 0.22（plan.h:35），**未見 6 步蒸餾模型的官方 TeaCache 校準數據**（calibration.md 的 6 步閘 E0/E1 是量化/Spark 校準，非 TeaCache 閾值校準）。
- ≥12 步才啟動「正式」保護帶與雙音訊門（make.cpp:155、tricks.md:205「steps ≥ 12 … 24% warmup + 20% cooldown」）。

### 2.3 CLI 控制
- `--step-cache <off|reuse|tea|taylor|reuse+tea|reuse+taylor>`（預設 off，plan.h:34 區/SKILL.md:317）
- `--step-cache-thresh`（預設 0.22，plan.h:35）
- `--step-cache-alpha`（預設 −0.15，plan.h:36；僅 taylor 使用，MMSE 阻尼為 6 步 LCM 實證調得，tricks.md:205）
- `--reuse on|off`、`--reuse-blocks <n>`（預設 30，make.cpp:47/373-375）、`--reuse-anchor`（預設 0，plan.h:32）、`--reuse-schedule adaptive|flat`（預設依 mode；adaptive 依 anchor 後相對步數縮放，make.cpp:120-124/362-367）
- 裝置端 ReuseCache（KV 塊跨步快取 + pinned 記憶體 + 複製串流預取）：`native/src/plan/cache.h:16-45`、`cache.cu`（`begin_load_step` 於 block0 計算前即預載，boundary 錨點寫回原位以零重排還原，cache.cu:170-183、:312-313 附近）。

### 2.4 對 6 步蒸餾 LoRA（預設 Pika 階梯）的風險
預設 `default.txt:3` 的 knots 即 6 步階梯 + pika flex LoRA（default.txt:1-4）。風險列於 §8。

### 2.5 與 windowed 渲染的互動
- 視窗渲染路徑（engine.cpp:743-747 `win_attn`）**只保留 Spark，明確把 `reuse` 清 off**（engine.cpp:744；windowed.cpp:284-285 同樣清 reuse/adaptive）；`windowed.cpp` 全程不引用 `step_cache` 的其他模式，亦不經 `StepCacheRunner` → **推論：windowed（pin 或 average 皆然）渲染中 TeaCache/TaylorSeer 實際不生效**（由程式碼結構判定；上游檔頭備註 `models/dit/sampler.h` 註解亦稱 windowed 不帶 step cache — 該註解行未逐字覆核，標 NOT_VERIFIED）。

---

## 3. TileShare（arXiv 2610.32233）— Video VAE 解碼器

文件宣稱：README.md:37、README.md:327（「`k=6` TileShare ViT3D Video VAE decoding」）、tricks.md:240 #66（最完整描述）。

### 3.1 它 tile 的是什麼
**影片 VAE 解碼器（NonCausalViT3D decoder）的空間 tile**，非去噪步、非 DiT：
- 常數：`native/src/models/vae/video/decode.cpp:38` `k_tileshare_start = 6` — 前 6 層（layers 0–5）逐 tile 完整跑；layers 6–35 對重疊空間 token 去重（~38.5% 更少 QKV/out/FFN tokens），attention  Gathering 完整 tile 的 K/V、只計算 Voronoi 歸屬的 Q 列（tricks.md:240）。
- 融合：tile 邊界以 `tile_weight_1d` 衰減權重（decode.cpp:44-50）做 FP32 精確混合；1 GiB micro-batch 模式下把混合累加器塞進 `buf_qkv` 未用尾段（0 額外 VRAM）。
- Micro-batch：`decode.cpp:40-42` `attn_micro_batch`（L2 ≥32 MB 裝置 batch≤4）；`k_max_tile_batch=24`、`k_ff_tile_slice=24`（decode.cpp:37）。
- 啟用條件：`decode.cpp:256-257` 需 plan.tileshare 且非 single_tile 且空間 tile 數 > 1；`decode.cpp:407` `want_ts = is_int4` — **TileShare 只接在 INT4 解碼器路徑**（主鏈 `decode.cpp:~700-744` 於 `is_int4` 分支內 call `set_tileshare(exec, k_tileshare_start, ...)`（~525）與 int4 fallback 路徑（~744-764）各一處）。

### 3.2 CLI 控制
- **沒有 `--tileshare` 旗標**。開關 = `--quant vae-dec=int4`（選中 INT4 解碼器後由 VRAM 預算自動選 TileShare 配置：`select_decode_choice` decode.cpp:405-430，TileShare 路徑另有 `ts_cap` ≤1 GiB 時的 800 MB 上限）。
- **宿主關鍵限制**：`engine/options.cpp:507-513` — `vae-dec=int4` 在 `linear::supported(int4)` 不成立的 compute capability 直接報錯「s4x4 MMA removed on sm_90+」。依 docs/cli.md 的精度表（s4x4 僅 sm_86/89），**RTX 5060 Ti（sm_120）無法啟用 TileShare**，解碼器只能用 int8。此為 Area B 對本機最直接的可用性結論。

---

## 4. CUDA Graph 捕獲

- 全 repo（`native/src`、`native/apps`、`native/include`）區分大小寫搜尋 `cudaGraph`／`cudaGraphExec`／graph capture 相關符號：**0 命中**（唯一含 "Graph" 字樣者為 `native/apps/h3/preview.cpp|preview.h` 的圖示 HUD 用語）。
- 結論：**CUDA Graph 捕獲未實作**；推論迴圈以單串流 + kernel 直接 launch（+ pinned 記憶體 copy stream、event 同步）執行。無 CLI 開關。此為確定性結論（grep 可複現），非「宣稱未驗證」。

---

## 5. Prefix Cache / KV Warm Cache（Qwen3-VL 文字編碼器）

README.md:404 宣稱 server 模式保有 warm Qwen3-VL KV prefix cache（速度數字 NOT_VERIFIED）；SKILL.md:227 同。

### 5.1 實作
- Prefix 結構：`native/src/models/text/encoder.h:34-44` — 持有 Qwen3-VL 的 `ids / states / tags / **kv**（bf16 KV 快取）/ position / vision_keep / grids / pixel_digest`；`encode(..., std::optional<Prefix> cached, ..., bool save_prefix)`（encoder.h:77-82）。
- 跨請求保留：`native/src/engine/codecs.cpp:128-131`（codec impl 內 `prefix_sheets / prefix_vkeep / prefix_picture_label / std::optional<text_encoder::Prefix> prefix`）；命中判定 codecs.cpp:443-449 — 需 sheet 像素配置（`fitted`）、vision-keep 遮罩、picture label **完全相同**才算 hit（`prefix=hit|miss` 日誌）；hit 時 move-out 快取（:446-447），編碼後依 `use_prefix_cache` 回存（:459 區）。
- 編碼結果層級快取：`native/src/engine/cache.h:18-31` `Cache`（以 options 身份雜湊（SHA-256，engine/cache.cpp 內建實作）鍵控 prompt/sheet/guide/sound 編碼結果，`Result.is_hit`）；開機裝填 engine.cpp:288-308 `make_cache`、:375 掛入、:855 選項變更時重建；`serve.cpp:253` 於每請求 JSON 回報 `cache_hit`。零複製 shared_ptr 鍵設計見 tricks.md:208 #58。
- Warm 的三層：weights 常駐（serve 預設）、codecs 預載（`preload_codecs=on`，SKILL.md:227）、以及上述 encoder KV prefix。

### 5.2 CLI
無獨立 `--prefix-cache` 旗標；由 serve 模式（2+ 請求自動重複使用同 codec 實例）+ `--encode-cache on|off`（tricks.md:208 提及 `--encode-cache off` 可跳過雜湊）控制。

---

## 6. MultiDiffusion 長片上下文視窗（arXiv 2302.08113）

文件宣稱：README.md:39、107-119（「6 s 至 60 s+」、20.0 s 5-window 於 RTX 3090 平峰 15.5 GiB — NOT_VERIFIED）、README.md:362、tricks.md:221 #61、SKILL.md:164-186。

### 6.1 視窗規劃（`native/src/engine/pack.cpp`）
- `plan_windows()` pack.cpp:567-608：
  - 總長 <12 latent 幀或不符合 `5k+2` 相位 → 單 pass（:575）。
  - **VRAM 估算超過預算才自動開窗**（估算式 pack.cpp:453-463：400 MiB + tokens×78 KiB + 2560 MiB），自動窗依預算分級：≥14 GiB → 42、≥9 GiB → 27、否則 22 個 latent 幀（pack.cpp:586-587；latent→像素換算 `(t−2)/5×17+5`，pack.cpp:430-433）。
  - `--window-frames`（像素）經 `snap_window_tokens` 對齊到 `5j+2` 網格（pack.cpp:425-427）。
  - 預設 overlap（`--window-overlap 0`）：`win_t≥27 → overlap 12 latent（stride=win_t−12）`；`win_t==22 → overlap 7`；其餘 stride 對齊 5 的倍數（pack.cpp:465-472）。显式 overlap 以像素輸入、換算成 latent 後 clamp（:466-468）。
  - 音訊視窗以 `5/3` 時間縮放對齊 40 Hz ticks（pack.cpp:435-437）。
  - 最後視窗貼尾對齊（:594-595）；程式碼對 window 數無硬性上限 → **宣稱的 60 s+ 是基準自報而非編碼上限**（NOT_VERIFIED 未實測）。
- 每窗 RoPE：`window-rope` 預設 `local`（plan.h:39）；`global` 時每窗帶 `time_origin` 位移（pack.cpp:546）。
- 每窗 prompt 切分：以 ` || ` 或 ` | ` 分段，不足則末段重複（pack.cpp:610-642；SKILL.md:168）。
- 硬限制：windowed 禁止 `--cfg > 1.0`（pack.cpp:651-652，渲染端再守 windowed.cpp:645-646）；禁止 `--dwd-adapter`（windowed.cpp:647-648）；非均勻 sparse guide 剪枝與視窗不相容（pack.cpp:537-538、685-688）。

### 6.2 拼接機制（`native/src/models/dit/windowed.cpp`）
- 模式選擇：有 chain（pin 且 `noise_video` 已填）→ **sequential pin**；否則 → **stepwise MultiDiffusion average**（windowed.cpp:653-654）。`--window-blend auto`：無 guide（T2V/I2V）自動 pin，有 `--ref` 導引自動 average（engine.cpp:619-620）；pin 但 noise_video 未填 → 警告並退回 average（windowed.cpp:278）。
- **pin（順勢自回歸）**：依序逐窗跑完整去噪；已完成區以 `mask=0` 凍結（pin mask 寫入 windowed.cpp:170-181），乾淨 latent 定點拷回全域（:405-412），邊界做短音訊 crossfade（SKILL 称 75 ms，程式端在 :412 後的 audio blend，數值未逐字覆核）；chain 由上一窗 clean 輸出填充下一窗噪聲前綴（has_chain 來源 windowed.cpp:270、:200-201）。
- **average（MultiDiffusion 金字塔）**：步在外、窗在內的交錯迴圈（render_blended_windows windowed.cpp:526-655）— 每步各窗對當前全域 latent 去噪，依 `pyramid_weights`（pack.cpp:439-450，端點三角权重，由 pack.cpp:487-488 掛進每窗）加權累計，`blend_f32`（windowed.cpp:76-80）以 σ 混合回全域（:513-516）；不再與其他窗重疊的窗 `retire` 併入（:556 起）。 seams 以重疊區 rel_l1 做自診斷（:61-75、:551-554）。
- 視窗間要求等形 layout/cond（:261-269），否則拒絕（配合 6.1 的 guide-drop 限制）。
- 視窗模式下的加速器降級：reuse 強制 off（engine.cpp:744、windowed.cpp:284-285）；reblock cache 每渲染搬移重建（windowed.cpp:652）；TeaCache 見 §2.5（實際不生效）。

### 6.3 CLI
`--window-frames <像素>`、`--window-overlap <像素>`、`--window-blend auto|pin|average`、`--window-rope local|global`（預設 `0 / 0 / auto / local`，plan.h:37-40、SKILL.md:320）；JSON API 欄位 `window_frames / window_overlap / window_rope / window_blend`（SKILL.md:251）。

---

## 7. 加速器 × 模式相容矩陣（速查）

| 特性 | 預設 | 單 pass 影像 | 單 pass 影片 | windowed 影片 | sm_120 可用 |
|---|---|---|---|---|---|
| Spark | preset on（給 --checkpoint 即 off） | <12288 rows 自動 dense | ✅（範圍內） | ✅（每窗獨立規劃） | ✅ FP8 |
| TeaCache/Taylor | off | steps<5 無效 | ✅（≥12 步完整、5–11 最多跳 1） | ❌（不經 StepCacheRunner） | ✅ |
| Reuse（KV 跨步） | off（pcrg 自動全開 engine.cpp:233-239） | 依 blocks>0 | ✅ | ❌ 強制 off | ✅ |
| TileShare | 需 vae-dec=int4 | 影像 VAE 與之無關 | 僅 int4 解碼器路徑 | 同左（解碼端） | ❌（sm_90+ 拒 int4） |
| CUDA Graph | — | 未實作（全 repo 0 命中） | 同左 | 同左 | — |
| Prefix KV / encode cache | serve 自動 | — | serve 第二請求起 hit | 同左 | ✅ |

---

## 8. 低步數（6 步蒸餾）風險彙整

1. `steps < 5` 時 step cache 全家族靜默停用（make.cpp:154）— 4 步 piFlow 配方（cli.md:164 區）加 `--step-cache tea` 無效且無警告。
2. 預設 6 步階梯（default.txt:3）下 TeaCache **全程最多跳 1 步**（僅 step 3–4 候選、`consec_skips>0` 封殺，make.cpp:162-163）→ 提速天花板約 1/6；跳與否完全取決於單一 rel_l1 與 0.22/0.30 預設閾值。
3. **閾值尺規错配**：0.22（預設）與 0.30（README/cli 建議）都是在 25 步 Euler + 完整 warmup/cooldown 脈絡下校準的；6 步 LCM 蒸餾梯的 x0 差分分布明顯不同，未见官方 6 步 TeaCache 校準（calibration.md 的 6 步材料是量化/Spark，不是 TeaCache）。低步下更容易 under-skip（白開）或—若手動調高閾值—誤跳尖峰步造成模糊/唇形漂移。
4. 5–11 步分支的 rel_l1 在有音訊時是 video+audio 混合值（sampler.cpp:366-370），且**沒有 ≥12 步才有的 audio 第二道獨立門**（make.cpp:160 vs 163）→ 對話場景音訊變動會主導判跳：音訊劇烈時保守不跳（损失提速），音訊平緩但畫面劇變時可能被音訊低差掩護而誤跳。
5. TaylorSeer 於 6 步只有 `step==steps−2` 一個候選步（make.cpp:164）；`α=−0.15` 是针对 6 步 LCM 蒸餾的 MMSE 實證值（tricks.md:205），換蒸餾器/LoRA 後不保證仍成立（未實測）。
6. TeaCache 與 windowed 長片路線互斥（§2.5）：長片（自動開窗）產線實際上享受不到 TeaCache，僅剩 Spark 與 prefix/encode cache。
7. Spark 的 warmup（步與列雙重 20%）與 topk 調參是在 6 步 E1 校準脈絡定檔（calibration.md、README「2d/20%」），README/cli 另一組推薦 0.15/0.12 是 25 步語音情境——兩組數字不可互換套用。
8. TileShare 與 CUDA Graph 皆與步數無關；本機（sm_120）TileShare 不可用（options.cpp:507-513）、CUDA Graph 不存在，低步優化只剩 Spark + step-cache 家族。

---

## 9. NOT_VERIFIED / 限制清單

- 所有性能數字（2d/20%、跳 8–9/25 步、15.5 GiB 平峰、60 s+、prefix 0 MiB drift、38.5% token 削減等）皆為 README/SKILL/tricks 上游自報，本次未建置、未實測。
- `sampler.h` 檔頭對 windowed 不带 step cache 的註解、pin 模式 75 ms audio crossfade 的常數值：未逐字覆核（標記於 §2.5/§6.2）。
- TeaCache 之於 6 步蒸餾 LoRA 的品質影響：僅由 guard 結構與校準出處推論風險，未做 A/B。
- 未檢視 `kernels/attn/spark/refine.cu`、`skirt.cu` 的數值細節（top-p refine、skirt 語意僅到檔層級）。
