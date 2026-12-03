# tela R01 審計 — 領域 D：LoRA / 多參考圖 / 條件化 與 ComfyX 配方對等 + Server/CLI + 測試

- 基準 commit：`b193485926da2315feffa45b3698ea5909d54d0e`
- 方法：純靜態閱讀（read_file / search_files / grep），未執行建置或渲染。所有引用皆為該 commit 的 `檔案:行號`。
- 配方基準（ODA ComfyX）：MiniMax-H3 Ref2VA + pika-flex6 6-step LoRA（Diffusers/Kohya、ComfyX 預合併）、SelfLift 兩階段、sol_attn τ=1.3、sol_vae、CFG=1.0、1344×768、124 幀、24fps、多參考圖 + 參考音訊、固定 seed、固定 sigma schedule。

---

## 1. LoRA 子系統（native/src/lora）

### 1.1 支援格式與鍵名映射
- 因子對副檔名同時支援 Diffusers `.lora_A/.lora_B` 與 Kohya `.lora_down/.lora_up`：`native/src/lora/stack.cpp:17`。
- 鍵名候選自動嘗試 4 種命名空間：裸 key、`model.` 前綴、去 `diffusion_model.` 前綴、Kohya `lora_unet_*`（`.`→`_`）映射：`stack.cpp:18,67-85`（`kohya_key` `stack.cpp:67-73`、`find_file_key` `stack.cpp:77-85`）。
- alpha：優先讀 `<stem>.alpha` 張量，否則讀 safetensors metadata `lora_alpha`（非法值明確報錯）：`stack.cpp:26-43,171-172`。
- 有效倍率 `scale = strength × (alpha / rank)`，alpha 缺席時 `alpha := rank`（即 scale = strength）：`stack.cpp:215-220`。
- 同一線性層的 LoRA rank 必須一致，否則報錯：`stack.cpp:204-206`；因子 dtype 限 bf16/f16/f32，自動轉 bf16：`stack.cpp:45,207`。
- CPU 側測試涵蓋 Kohya 映射：`native/tests/cpu/lora_kohya.cpp`。

### 1.2 套用模式：:fold / :branch / :ref
- `Apply` 列舉只有 `fold` 與 `branch`：`native/src/lora/lora.h:20-24`；`File{path, strength, apply}`：`lora.h:26-30`。
- CLI 語法 `--lora none|file[:strength[:fold|branch|ref]]`：`native/apps/h3/main.cpp:49`（usage 字串）。
- 第三段 `ref` 不是 Apply 模式：它在 `options.cpp:247-251` 被特殊攔截，把該 LoRA 登記成 **CodecOPSD 參考分支 LoRA**（`options.codec_opsd.lora / .lora_strength`）。預設參考 LoRA 檔名 `codecopsd_minimax_h3_ref2va.safetensors`：`native/src/engine/codecopsd.h:12,27`。
- `:ref` 分支的實際生效點：`model.ref_lora->add_qkv / add_fc1 / add_fc2_gate / add_out` 只套在 ref-token 區段（`ref_active`/`RefBlock` 守衛）：`native/src/models/dit/block.cpp:97,116-121,167,248-284,346`；ref-branch 實作於 `native/src/lora/ref_branch.cu`（標頭 `lora/ref_branch.h`），只在 ref tokens 上跑低秩增量，主分支權重不變。
- 預設啟用條件：`codec_opsd.lora` 非預設檔或 ref-tokens 啟用時才掛：`native/src/engine/engine.cpp:110`。

### 1.3 :fold 機制與量化互動（核心問題）
- fold 的 GPU kernel（`fold_test`）：以 fp32 計算 `dW = B @ A`（`Aᵀ@x` 檢查版 `fold_test_x`），bf16 權重 + bf16 因子（`A` 為 rank-major）；註明 kernel 確定性可逐位重現：`native/src/lora/fold.cu:22-48`（B 舍入到 bf16 見 `:29-31` 註解）。
- 掛載管線（INT8/INT4/W4A8/NVFP4 checkpoint 通用）：`weights.cpp:204-218` —
  1. 判斷該 linear 是否有 fold 因子（`factor_bytes(..., fold, key)` `weights.cpp:206`）；
  2. 讀原始存儲格式 → **dequantize 成 fp32**（`weights.cpp:212`）；
  3. 在 fp32 上累加所有 fold 因子（`lora::fold` `weights.cpp:214`，多檔 gather 於 `stack.cpp:112-163`，rank 累加 `stack.cpp:130-131,157`）；
  4. **重新量化到目標格式**（`quantize_weight` `weights.cpp:215-217`），且被 patch 過的權重用量化的隨機種子來源改用「權重名派生 seed」（`seed_of(linear.key)` `weights.cpp:216`、`lora.h:56`）→ 同 key 的 requant 噪声確定性一致。
- 記憶體預算知道 fold 需要 value+stage+factor scratch：`ResidencyPlan{blk_needs_fold_or_convert, blk_factor_bytes...}`：`weights.cpp:578-584`。
- **限制**：自包含（pre-quantized）W4A4/INT4 或 NVFP4 checkpoint **拒絕 :fold**，錯誤訊息直接建議改 `:branch` 或餵未量化 INT8/BF16 base：`weights.cpp:612-626`；adapter overlay（如 pi-H3 DWD）同被拒：`weights.cpp:627-632`。
- 明確 `--w4a4-weights` sidecar 路徑：該 linear 的 fold 因子**不再套用**並印警告（export 時已烘焙）：`native/src/models/dit/w4a4.cpp:161-167`（`fold_loras` 欄位 `w4a4.cpp:37`）。
- `--dwd-adapter` 一律以 fold/1.0 掛入：`engine.cpp:209`。

### 1.4 :branch 機制
- GEMM 之後追加低秩 delta（`lora::branch` add）：`native/src/engine/pack.cpp:1903-1916`；FC1 gate 版 `branch_gate`：`pack.cpp:2443-2465`；branch 的 rank 補零到 8 的倍數：`stack.cpp:93-94`；scratch 與槽位排程：`sampler.cpp:608`（`ref_lora->scratch_bytes`）、`model.h:148`（`branch_scratch / ref_branch_scratch`）。
- 與 fold 相反，:branch 不 Requ ant、不動基礎權重，可在 pre-quantized checkpoint 上使用（weights.cpp:620-626 的官方建議路徑）。

### 1.5 多 LoRA
- `--lora` 可重複給多次（每次 push 一個 `lora::File`）：`options.cpp:253-257`；`none/off` 清空全部：`options.cpp:238-242`；fold 與 branch 兩堆各自合併（`split_stack` 依 apply 過濾）：`engine.cpp:211-216`。未發現 LoRA 檔數上限。

---

## 2. 條件化對等表（配方功能 → tela 支援度）

| # | 配方功能 | 狀態 | 證據 |
|---|---|---|---|
| 1 | MiniMax-H3 Ref2VA 引擎 | SUPPORTED | `skills/tela/SKILL.md`（Ref2VA/Multi-Ref 引擎定位）；`native/src/engine/request.cpp` 請求 schema |
| 2 | pika-flex6 6-step LoRA（Diffusers/Kohya 合併） | SUPPORTED | 雙格式直載 + :fold：`stack.cpp:17-18,67-85`；fold kernel `fold.cu:22-48`；掛載 `weights.cpp:204-218`；`--lora` 語法 `main.cpp:49` |
| 3 | 6-step 短 sigma schedule | SUPPORTED | `--steps 6`（`options.cpp:359-362`）或 `--knots` 7 值 CSV（嚴格遞減，`options.cpp:110-118,363-365`；序列化驗證 `request.cpp:206-207,347-349`）；預設 6-knot 階梯 `engine.cpp:139-151` |
| 4 | CFG=1.0 | SUPPORTED | `--cfg` 任意 ≥0 float：`options.cpp:340-343`、`main.cpp:133`；pdd 預設即 cfg=1.0：`options.cpp:499`；CFG=1 走單分支快速路徑：`engine.cpp:423`（cfg>1 才加 unconditional 分支） |
| 5 | 多參考圖輸入 | SUPPORTED | `--ref <圖片>` 可重複 → `cli.sheets`（`main.cpp:124,390-410`）→ `h3_inputs.sheets/sheet_count`（`native/include/h3/engine.h:51-52`，Qwen3-VL `<Picture 1..N>`）；每張可附 `:<mp>` 縮放（`main.cpp:124-127`、`serve.h:145-160`）；全域 `--sheet-megapixels`：`options.cpp:375`；張數無硬上限（僅非空/正尺寸驗證 `geometry.cpp:78-83`、`engine.cpp:490-495`） |
| 6 | ref strength/scale 旗標 | PARTIAL | 僅有 per-picture megapixels 縮放（`geometry.cpp:58-66`、`fit_mp` `geometry.cpp:100-102`）；**無獨立「參考強度」float**（options/request 層無對應欄位） |
| 7 | 參考音訊條件化 | SUPPORTED | `h3_inputs.audio` PCM + `audio_rate`（`engine.h:55-56`，auto=有音訊即 forced）；`forced|generate|none`（`request.cpp:166-167`；`stages.h:59`）；無外部音訊時自動取 guide 影片內建音軌當參考音訊：`serve.h:218-220`、`main.cpp:393,427`；packed `has_ref_audio` 條件旗：`pack.cpp:348,384,662`；audio VAE 固定 fp32：`options.cpp:186-187`（32 kHz/40 幀率 `geometry.cpp:14,17`） |
| 8 | 固定 sigma schedule（override） | SUPPORTED | `--knots`（見 #3）；`--shift <vid[:aud]>` 範圍 [0.01,300]：`options.cpp:366-372`、驗證 `request.cpp:377-392`；piflow 專用 shift 化 schedule：`engine.cpp:141` |
| 9 | 固定 seed | SUPPORTED | `--seed`（`main.cpp:149`，`-1`=隨機）；`in.seed`（`engine.h:56`「0=時鐘派生，固定值可重播」）；server JSON `seed` 欄：`serve.h:47` |
| 10 | 初始 latent 釘選（pinning） | ABSENT | `h3_inputs` 無 latent 輸入欄位（`engine.h` 全欄位無 latent-in）；`noise[]` 是「每 knot 一個去噪步噪声水平」且必須 ⊆ knots（`request.cpp:42-43`、`engine_modalities_samplers.cpp:10`），非 latent 注入 |
| 11 | CFG 值域 | SUPPORTED | 同 #4 |
| 12 | sol_attn solver（τ=1.3） | ABSENT（近似 PARTIAL） | 僅三個 sampler：`lcm`(預設)/`euler`/`piflow`：`native/src/models/dit/model.h:35-38,57`；`piflow` 內部就是 euler 流更新：`sampler.cpp:107`；CPU 測試斷言 `heun` 等被拒：`tests/cpu/model_sampler_names.cpp:10-16`。無 sol_attn、無 tau 參數；最接近的語義是 flow schedule 的 `--shift`（時間扭曲，非 solver） |
| 13 | sol_vae | NOT_VERIFIED | 選項層只有 VAE 精度開關（`vae-enc=int8|fp16`、`vae-dec=int8|int4`：`options.cpp:178-190`），未發現任何 VAE「solver」概念 |
| 14 | SelfLift 兩階段生成 | PARTIAL | 無 CLI 層 img2img/refine 階段或 latent 接力欄位；模型內建 `token_refiner` 精修區塊（載入 `weights.cpp:220-233` `load_refiner_pinned`、`stack.cpp:56` refiner norm 鍵）；外部近似＝`--guide` 影片條件（`geometry.cpp:70-76`，≥5 幀、須恰 24fps）與 `--ref-tokens full|codec[:drop]|pcrg[:drop[:sigma]]`（`options.cpp:193-221`，預設 drop 0.70 / pcrg sigma 0.40）+ `:ref` LoRA（§1.2） |
| 15 | 低步數 preset（pdd，euler+CFG1.0+內建 sigmas） | SUPPORTED | `apply_pdd_defaults`：`options.cpp:489-505`（未明示 knots/steps 時自動套 preset sigmas、euler、cfg=1.0、16 MP）；測試 `tests/cpu/model_pdd.cpp` |
| 16 | 多參考圖張數上限 | PARTIAL | CLI 無上限（見 #5）；HTTP server JSON 對 `sheets` 物件鍵數限制 ≤16（超過 16 張陣列被拒、要求 ≤16 鍵物件：serve.cpp 本體解析段 `serve.cpp:380-384` 附近）；prompt ≤1 MiB：`serve.h:169-181` |

---

## 3. 解析度 / 時長 / 幀率

- 尺寸規則：輸出 `width%32==0 && height%32==0`（`geometry.cpp:96-97`，`canvas_multiple=32` `geometry.cpp:15`）。**1344×768 可表示**（1344=42×32, 768=24×32）。
- 畫布上限常數 `canvas_max_pixels = 768*1344`（=1.032 MP，`geometry.cpp:16`）；guide/sheet 的內部參考畫布以短邊 768、上限同值自動縮放（`geometry.cpp:16,26-37`）。**1344×768 恰好在上限**，不會再被內部縮小。
- 幀數規則：輸出幀數必須 `≡5 (mod 17)`（`geometry.cpp:89-91`，`clip_frames` 同規則 `geometry.cpp:39`）。**124 = 17×7+5 → 恰好合法**；latent 幀數映射 `latent_frames = (f-5)/17*5+2`（`geometry.cpp:52-56`）→ 124 幀對應 37 個 latent 幀（時間 VAE 為 17→5 壓縮，非 ComfyUI 的 4k+1→k+1）。
- 預設：無 guide/frames 時 73 幀（`geometry.cpp:93`）；`--frames n≥0`（`main.cpp:156`）；`--target-frames`（音訊秒數推導，options 層 `options.cpp` 對應 `target_frames` 欄位，驗證見 `tests/cpu/engine_geometry.cpp`）。
- fps：引擎**固定 24 fps**（常數 `geometry.cpp:14`；guide 非 24fps 直接拒絕「the engine renders at 24」`geometry.cpp:74-75`）。無輸出 fps 旗標。
- 尺寸輸入旗標：`--size <0.92mp|WxH>` 或 `--width/--height`（須成對，`main.cpp:159`；usage `main.cpp:49`）；`--megapixels`（`options.cpp:373`）、`--guide-megapixels`（`options.cpp:374`）。

---

## 4. CLI 與 HTTP Server

### 4.1 CLI（`native/apps/h3/main.cpp`）
- 子命令：`render / serve / quantize / opsd / validate / doctor`（usage `main.cpp:49-56`、`SKILL.md` doctor 段落）。
- `render` 完整旗標集（`main.cpp:49`）：`--ref <path>[:<size>] ...`（重複、自動辨識 image/video/audio：`serve.h:140-150`，副檔白名單含 wav/mp3/flac/ogg/m4a）、`--prompt[@file]`、`--prompt-neg`、`--cfg`、`--sampler <lcm|euler|piflow>`、`--steps`、`--shift`、`--knots <csv>`、`--size|--width/--height`、`--audio forced|generate|none`、`--lora`、`--ref-tokens`、`--ref-mask`、`--dwd-adapter`、`--image-vae`、`--frames`、`--seed`、`-o`、`--name <template>`、`--quant <part>=<type>...`（dit=bf16|int8|int4|w4a8|nvfp4|nvfp4a8、vae-enc/dec、text、audio：`main.cpp:55`）、`--key value` 直通 engine 選項。
- 多 guide = 批次跑多段並自動接龍（`main.cpp:357-358,419-427`）。
- 輸出命名：省略 `-o` 時在 `$TELA_OUTPUT_DIR`（預設 `~/tela-output/`）用 ComfyUI 風格模板 `%date:yyyy-MM-dd%_%counter%_%guide%_%prompt%_s%seed%` 自動命名，永不覆寫（自動 `_00001` 遞增，`TELA_OVERWRITE=1` 才覆寫）；`--name` 支援 `%time% %ref% %model% %quant% %w% %h% %frames%` 與 `/` 子資料夾：`main.cpp:56`、`docs/cli.md:92,315-317`；測試 `tests/cpu/engine_output_name.cpp`。
- 模型根目錄相容 ComfyUI：`--models` → `$TELA_MODELS` → `$H3_MODELS` → `~/.tela/models` → `~/ComfyUI/models`（`docs/cli.md:9,269`）。

### 4.2 HTTP Server（`native/apps/h3/serve.cpp` + `serve.h`）
- 路由（實作 dispatch）：`GET /health`（`serve.cpp:263`）、`POST /free`（`serve.cpp:269`）、`POST /render`（`serve.cpp:277`）；文件示例 `docs/cli.md:240-250`。非上述路由/方法回 400（`serve.cpp:288`）。
- 請求體：JSON ≤16 MiB（`serve.cpp:45,138`）；`RenderJob` 欄位：`refs[] / prompt / prompt_neg / size(WxH 或 mp) / width / height / frames / seed / audio / sampler / out / options[]`（`serve.h:42-47`；JSON 解析 `serve.h:335-344`）。一次 `/render` 僅接受一個 guide 影片（`serve.cpp:177`）。
- 執行語意：**持久引擎**——啟動 `h3_open` 一次（`serve.cpp:387`），配置不變時跨請求復用 DiT/codecs/Qwen3-VL `<Picture>` KV prefix cache（`docs/cli.md:231`：10 次渲染 0 MiB VRAM 漂移；響應 `cache_hit` 欄 `serve.cpp:253`）；設定有變時以 `h3_set` 熱重建（`serve.cpp:233`）。全域 `render_mu` 串行化 render/free（`serve.cpp:154,228,270`），同步回 JSON。
- 錯誤/OOM 診斷：請求解析錯誤統一 `{"ok":false,"error":"want <欄位>..."}` 400（`serve.cpp:203,280-283`）；引擎失敗以 `h3_error()` 原文入 500 JSON（`serve.cpp:240,272,283,388`）；CUDA 層錯誤帶 `file:line: 運算式: cudaGetErrorString`（`native/src/core/check.cpp:303,309`）；OOM 回報專屬回歸測試 `tests/cpu/core_oom_report.cpp`；`POST /free` 於渲染中回 refuse/error JSON（`serve.cpp:269-272`）。
- `tela serve` 的 VRAM 策略文件：6–24 GB 串流配置、`tela doctor --json` 健康檢查（`SKILL.md` Quick Orientation）。

---

## 5. 測試與 CI

- 三層測試目錄（`native/tests/`）：
  - `l0/`：GPU kernel 單元（heap、attn dense 等 `.cu`）。
  - `l1/`：GPU 模型級/端到端：`engine_render.cpp`（端到端渲染）、`model_lora_fold.cu`（LoRA fold golden）、`model_load/model_reuse/model_block/model_sampler`、`kernels_linear_{int8,bf16}_golden`、`text_encoder_{encode,layer,vision,weights}`、`vae_{encode,decode,image_decode}`、`audio_vae_{encode,decode}`、`plan_cache.cu`。
  - `cpu/`（34 支）：`engine_options / engine_request / engine_pack / engine_geometry / engine_serve / engine_output_name / engine_cache / engine_codecopsd / engine_media / engine_modalities_samplers / lora_kohya / model_sampler_names / model_pdd / model_w4a4_checkpoint / model_pih3_adapter / core_oom_report / core_safetensors / kernels_nvfp4_format / kernels_w4a4_c / kernels_linear_int4_hsvd / vae_fit` 等——選項解析、請求驗證（noise⊆knots、knots 嚴格遞減、shift 範圍）、sampler 名稱白名單、KV cache、server JSON 解析都有覆蓋。
- 測試登記：`native/CMakeLists.txt`（ctest 註冊，label 區隔 cpu/gpu）；測試規約見 `native/tests/AGENTS.md`。
- CI：`.github/workflows/` 僅兩個——`release.yml` 在 release 建置後跑 `ctest --test-dir build --output-on-failure -L cpu`（`release.yml:101`，即 **CI 只自動跑 CPU 層**；l0/l1 需 GPU、手動執行）；`perf-lint.yml` 為效能/風格靜態檢查。無單獨 PR 觸發的 GPU 測試 job。

---

## 6. 配方缺口清單（供 R05）

1. **sol_attn / τ=1.3**：ABSENT。無同名 solver、無 tau 旗標；語義上最接近的是 flow-schedule 扭曲參數 `--shift`（`options.cpp:366-372`）＋ `piflow`(=euler-flow) 更新式（`sampler.cpp:107`）。需做 τ→shift 數值對映與逐位比對驗證（τ=1.3 的 schedule 亦可直接用 `--knots` 匯入等效 sigma）。
2. **sol_vae**：NOT_VERIFIED。引擎只有 VAE 精度選項（int8/int4/fp16），無 VAE solver 概念。
3. **初始 latent 釘選**：ABSENT。僅 seed 可重播；若要與 ComfyX latent 逐位對齊，需另闢 latent 注入口或先驗證同 seed 初始 noise 產生器一致（`request.cpp:42-43` 的 noise 欄是步噪声不是 latent）。
4. **ref 強度**：PARTIAL。無參考條件強度 float，僅 per-reference megapixels 縮放；如配方依賴 ref strength，需以 mp 縮放或 ref-tokens drop 率近似並 A/B。
5. **SelfLift 兩階段**：PARTIAL。無兩階段 latent 接力 API；等效路徑＝模型內 token_refiner（`weights.cpp:220-233`）＋ `--guide` 影片條件 ＋ CodecOPSD ref-tokens（codec drop 0.70 / pcrg sigma 0.40，`options.cpp:193-221`）＋ `:ref` LoRA（`options.cpp:247-251`）。需品質 A/B。
6. **:fold 與 pre-quantized checkpoint**：自包含 W4A4/INT4/NVFP4 checkpoint 拒絕 :fold（`weights.cpp:612-626`）。pika-flex6 在 INT8 checkpoint + w4a8 路徑可 fold（dequant→fold→requant，`weights.cpp:204-218`）；但 Blackwell NVFP4 自包含檔要走 :branch 或保留未量化 base。
7. **幀數 17k+5 格律**：124 幀恰好合法（17×7+5），但配方若改長度需守 `≡5 mod 17`；latent 時間映射 17→5 與 ComfyUI (4k+1) 不同，跨引擎接續 latent 不可直接搬。
8. **多參考張數**：CLI 無限、server JSON sheets ≤16（`serve.cpp:380-384`）；prefix cache 對多圖 KV 的 VRAM 成本隨張數線性成長（`docs/cli.md:231` 的 0 MiB 漂移宣稱是針對固定 refs 快取命中場景）。
9. **fps**：固定 24，無法輸出其他幀率（`geometry.cpp:14,74-75`）— 與配方 24fps 一致，無缺口。
10. **CI 僅覆蓋 ctest -L cpu**（`release.yml:101`）：LoRA fold golden（`tests/l1/model_lora_fold.cu`）與端到端 `engine_render` 屬 GPU l1，需在 ODA/目標 GPU 手動執行作為 R05 驗收門。

---

## 7. 未驗證項目（NOT_VERIFIED 彙整）

- sol_vae 對應機制（無從驗證）；
- `:branch` 在 quantized 路徑下與 fold 的數值差異幅度（無測試斷言覆蓋，僅有 cpu lora_kohya 與 l1 model_lora_fold 的 fold golden）；
- Qwen3-VL vision-rows 對「多參考圖超出某張數後」的品質/VRAM 行為（`stages.h:26-27` 有 `vision_rows/sheet_vision_count` 欄位但無壓力測試證據）；
- `native/tests/AGENTS.md` 的具體規約文字（檔存在、本窗口未逐行核對）；
- serve 端 GET 變體路由（實作僅見 `GET /health`、`POST /free`、`POST /render`，`serve.cpp:263-288`；`GET /render` 於 `docs/cli.md:243` 示例為 POST，無 GET dispatch 證據）。
