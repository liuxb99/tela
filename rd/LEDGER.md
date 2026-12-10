# tela 原生 CUDA 引擎研發 Ledger（ODA 整合評估）

**任務**：在 ODA 實機研究 sfumato-ai/tela（原生 C++20/CUDA 推理引擎），評估整合進現有 MV 自動化產線。目標：<100 s/鏡 → <80 s/鏡 → 60 s/鏡（畫質/一致性/音畫同步不可明顯退化）。

## 上游與授權
- 上游：`https://github.com/sfumato-ai/tela` @ commit `b193485926da2315feffa45b3698ea5909d54d0e`（2026-12-02 22:33 +0100，clone 於 `D:/AI-Design/tela-native`，54MB，55 .cu / 609 C/C++）
- 授權：**Sfumato Source-Available Community License v1.0**（2026-12）。個人/非商業/年營收與累計募資皆 <US$1M 之實體：可自由使用、修改、編譯、合併、分發（可撤銷 revocable）。達門檻須向 francesco@sfumato.ai 購商業授權。再分發：保留 LICENSE + 標明修改 + 下游受同條款。模型權重各自授權（MiniMax-H3、Qwen3-VL、BigVGAN、Ostris VAE、社群 LoRA）。
- **合規判定**：ODA 內部研發與自用產線＝免授權費路徑；若產品商業化需先確認營收門檻。移植程式碼入我方倉庫時必須附 LICENSE 註明來源與修改。

## 環境實測（2026-12-01）
- Host：DESKTOP-ODAQN0D（tailscale 100.123.189.11），Windows 11，**RAM 63.3 GB（≠任務假設 128GB）**
- GPU：**1× RTX 5060 Ti 16GB（sm_120）可用**；Intel Arc 140T iGPU（OK）；**第二張 5060 Ti PnP Status=Unknown（疑似 USB4 斷線）**→ R06/R09 雙卡階段前嘗試復原（windows-egpu-stability）；單卡研發不受阻
- CUDA Toolkit 13.3（nvcc V13.3.33）、驅動 610.88、cmake 4.4.2、VS2022 Installer 存在（MSVC 待查）、git＝`C:/Program Files/Git/cmd/git.exe`
- 磁碟：D: 剩 1.1TB

## 正式產線基線（比較基準，來源＝minimax-h3-acceleration skill 實測記錄）
- 配方：pika-flex6-ref2v（NVFP4 凍結配方，PR #37 PASS）＋ SelfLift 保守版，1344×768×124f@24，CFG=1.0，sol_attn/sol_vae，雙 worker 單卡架構
- 速度：暖機穩態 **120–145 s/鏡**（100 鏡收官 P50=145s / P95=228s / mean=159s；分帶 107f 123–127s、124f 133–137s）；VRAM 峰 15,631–16,311 MiB；單鏡 wall 拆解：SelfLift ≈90%（HR 3步 77–79s 含每鏡 ~12s setup、LR 3步 ≈25s）、VAE ≈5.6%、SaveVideo ≈3.7%
- 冷啟 >1000s（含模型載入+TE init）；每鏡 GPU 端重建 +60–100s（閒置後）

## 权重盤點（tela 需求 vs 本機 Shared/models）
- 已有：ref2va_int8_convrot 32G、fl2va_nvfp4_dmitrydb 11G、pika_h3_flex_ref2va_comfy_bf16 1.9G、TE qwen3vl nvfp4_awq 15G、video_vae int8/fp16、audio_vae fp32、sol_vae int8、latent_upscaler fp16
- **缺**：`minimax-h3-ref2va-int4.safetensors`（Sfumato 11.77GB）、`minimax-h3-ref2va-nvfp4.safetensors`（12.53GB）、TE `qwen3vl_32b_minimax_h3_int8_convrot.safetensors`（~24.5GB）、可選 image VAE/LoRA → R02/R03 前下載 ~49GB（來源 Comfy-Org/MiniMax-H3 + sfumato-ai/MiniMax-H3-INT4 + sfumato-ai/MiniMax-H3-NVFP4，下載前逐檔核對 HF LFS oid）
- 注意：tela 的 TE 預設吃 `int8_convrot` 格式；本機現有 TE 是 `nvfp4_awq` 格式（ComfyUI 路徑），**tela 能否吃 nvfp4_awq TE = NOT_VERIFIED**（等 area D 回覆）

## CLI/架構速記（docs/cli.md 全讀）
- 模型目錄 `~/.tela/models` fallback `~/ComfyUI/models`（可指本機 Shared）
- 精度旗標：`--quant dit=bf16|int8|w4a8|nvfp4|int4`、`dense=|sparse=fp8|int8`、`vae-enc/vae-dec`、`text=int8|int4`；nvfp4 需 sm_120/121、int4 W4A4 需 sm_86/89
- `--sampler lcm|euler|piflow`、`--knots`（預設即 **Pika 6-step ladder**！）、`--cfg`（預設 1.0）、`--shift 12/3`（雙流 flow shift）、`--spark on/off`+topk/warmup/min-rows、`--step-cache off|reuse|tea|taylor`、`--ref path[:size]` 可重複（圖片/影片/音訊）、`--audio forced|generate|none|path`、`--vram-budget auto|6gb|8gb|12gb|16gb`、`--window-frames/overlap/blend/rope`（MultiDiffusion）、`--ref-tokens full|codec|pcrg`、`--dwd-adapter`（pi-H3）
- LoRA：`--lora file[:strength[:fold|branch|ref]]`，支援 Diffusers `.lora_A/B` 與 Kohya `lora_unet_*`；INT4 用 `:branch`（BF16 runtime branch）、INT8 用 `:fold`；`tela quantize` 可烘 custom folded INT4/NVFP4
- Server：`tela serve --listen host:port`，常駐 DiT+codec+Qwen KV prefix cache，`POST /render`（JSON，回 wall_ms/dit_ms/decode_ms... 分段計時）、`POST /free`、`/health`；串行執行
- `tela doctor`：GPU/sm_arch/駐留計畫/模型/ffmpeg 檢查

## 與正式配方的初步 parity 疑點（待 area D 審計覆核）
- sol_attn（ComfyUI BlockSparseAttention selection=sol-attn, τ=1.3）↔ tela Spark：不同實作，等效性未證
- sol_vae（LBH sol-VAE int8_convrot）↔ tela vae-dec=int8（LBH 自家 convrot VAE）：tela 即 LBH-H3 系血脉？作者 Francesco Ligabue＝LBH 關聯需確認
- SelfLift 二階段 ↔ tela 無對應旗標初步證據 → 可能 ABSENT（R05 移植候選）
- 124 幀＝17k+5 網格 ✓（tela 文檔明列 73/124/209）；1344×768 需 multiple-of-32 ✓（1344/768 皆整除）

## 輪次記錄
### R01 源碼全面審計 — 完成（2026-12-03）
- 環境實測 ✔ / README+LICENSE+docs/cli.md 全讀 ✔ / 基線匯入 ✔ / 权重盤點 ✔
- 深度審計筆記四區全數完成（A 子代理後程補完寫檔）：`rd/audit/A-kernels-quant.md`、`B-accelerators.md`、`C-vram-models.md`、`D-recipe-parity-server.md`（含 file:line 引用）。
  - SM120 判定：`gpu_caps.cu check_sm120_device` 要求 SM major==12 且 minor∈{0,2}（5060Ti=12.0 過閘）；CMake `H3_HAVE_SM120_ARCH` 僅對 arch 120/120a/120f 開啟（CMakeLists.txt:141）；CUDA 13.2+ 才編譯 `fp4gemm_sm120.cu`（CUTLASS SM120 block-scaled MMA＝原生 NVFP4 Tensor Core）。
  - 精度路由（A 全檔覆核後**修正**先前「靜默退回」假設）：**無靜默精度 fallback**——所有 mismatch 顯式 throw（weights.cpp:595-610 載入端拒錯配、profile.cpp:79-87 決定層 throw、engine.cpp:399-402 執行期印 W4A4/W4A8/NVFP4/NVFP4A8 標籤）。`has_fp4` 硬編碼 cc==120||121；W4A4(int4 base) 在 cc≥90 被 dispatch 排除（s4x4 移除）；dense/sparse 預設 mma_fp8(cc≥89)。自足 NVFP4 ckpt 自動選 nvfp4 base 而非 nvfp4a8（options.cpp:521-527）。16GB 卡 DiT 低精度選項＝NVFP4/NVFP4A8/W4A8/INT8，engine 建議 w4a8（engine.cpp:633-638）。
  - 功能面：Spark top-k sparse（τ 可調）、TeaCache poly3、TileShare、CUDA graph、HTTP 常駐（/render 分段計時＋KV prefix cache）、LoRA fold/branch、MultiDiffusion 分窗、TE pageable/streaming 皆存在且有 CLI/Env 開關（詳見 B/C/D 筆記）。
  - **sm_120 加速器可用性修正（B 區）**：TileShare 僅掛 `vae-dec=int4`，而 int4 decoder 在 sm_90+ 被拒（options.cpp:507-513）→ **5060 Ti 不可用 TileShare**；CUDA Graph 全 repo 零命中＝**未實作**；TeaCache 在 6 步梯最多跳 1 步（天花板 ~17%，閾值校準於 25 步情境）；windowed 渲染強制關 step-cache（長片與步快取互斥）；Spark 6 步前 2 步必 dense、min_rows=12288（≤8MP 靜態圖實質 dense）。→ 6 步產線可用加速器僅 Spark、step-cache 單 pass、prefix/encode cache。
  - **R05 配方缺口清單（D 區）**：sol_attn(τ=1.3) ABSENT（僅 lcm/euler/piflow，需 --knots 匯入等效 sigma 或 τ→--shift 數值對映）；sol_vae 無對應概念；初始 latent 釘選 ABSENT（僅 seed 重播，跨引擎 noise 產生器一致性待驗證）；ref 強度不可調（僅 per-picture megapixels）；:fold 在自包含 NVFP4/W4A4 ckpt 被拒 → pika-flex6 需 INT8 base+w4a8 fold 或改 :branch；幀格 17k+5（124 恰合法）、時間 latent 映射 17→5 與 ComfyUI 4k+1 不同（跨引擎 latent 時間軸不可直搬）；fps 固定 24；server sheets≤16 鍵、單請求 1 guide。

### R02 Windows 原生編譯 — 完成（2026-12-03，實測證據在 `rd/logs/`）
- 工具鏈：VS 18 Community（MSVC 14.51.36231）＋ Windows SDK 10.0.26100.0 ＋ CUDA 13.3 ＋ CMake 4.4.2 ＋ Ninja 1.13.2。
- configure：`cmake --preset sm120` 成功（繞障：MSYS 下須顯式給 cl.exe/rc.exe/mt.exe 絕對路徑；CUDA 13 CCCL 需 `/Zc:preprocessor`，經 `-DCMAKE_CUDA_FLAGS=-Xcompiler=/Zc:preprocessor` 注入）。
- build 65/65 全過（`rd/logs/build-sm120c.log` + `dll-link.log`：h3.dll 節點兩次 LNK1104 系 transient 檔案鎖，重試即過）：產出 `native/build/sm120/h3.exe`(27.7MB)、`h3-bench.exe`、`h3-validate.exe`、`h3.dll`、tela_w4a4、全部 test_*.exe。
- `h3.exe --help` 正常（sfumato tela 0.3.2 abi v2）；`h3.exe doctor --json` 實測（`rd/logs/doctor.json`）：GPU cc=120 supported、16GB 預算 max_resident_blocks=50（DiT 可全駐留）、vram_free 15.2GB、驅動 13030、ffmpeg 8.1.2、音訊 VAE/影片 VAE int8 皆識別、checkpoint 六檔格式偵測正確（含 NVFP4 metadata）。
- 「必須實際生成影片」→ 見 R03 smoke（TE 下載完即跑）。

### R03 單卡最小模型驗證 — 全項 PASS（2026-12-03，smoke1+smoke2 實據）
- **smoke1.mp4 產出 PASS**（`render_exit=0`）：h3.exe 原生引擎實生成 h264 256×256@24、22 幀、AAC 音軌（`--audio generate`）、dur 0.917s；逐幀亮度 mean≈123-129/var≈2400/無 NaN/無黑屏（ffprobe+抽幀統計）；vision 覆核 f6：場景連貫（湖面日出、光線物理自洽）、提示三要素齊備，主體白鴿於 0.06MP  smoke 尺度結構失真＝低解析煙霧可接受、R10 正式解析度復測。
- 精度路由實據：引擎橫幅印 `int8.base.mma_fp8.mma_fp8`＋`streamed_blocks 27/50 resident`，與 A 區審計「無靜默退回、顯式標籤」一致；分段計時 enc=56.7s（TE Evict＋pageable，見 R08）/ dit=10.85s / vae=1.23s，total 84.6s。
- CLI 坑（實測）：①prompt 必須 `--prompt <text>`；②default preset 寫死作者檔名 → 顯式 `--checkpoint`；③`--frames 13` 自動貼上 17k+5 格＝22 幀（engine 自動對齊，非 bug）。
- 官方 TE `qwen3vl_32b_minimax_h3_int8_convrot.safetensors` 27.1GB 已入 models/text_encoders（SHA 與 HF manifest 一致）。
- smoke2（seed 43，同規格）**PASS＋GPU 直證**：`render_exit=0`，nvidia-smi 每 2s 取樣 150 點 → **util 峰值 100%、>50% 樣本存在、VRAM 峰值 11.8GB＜16GB**（kernel 真執行、顯存分配正確）；encode_ms=110.9s（TE pageable＋與 bench 併發搶磁碟）/sample 10.9s/decode 1.2s。→ **R03 五項驗收全 PASS**（kernel 執行✓、無靜默退回✓[顯式橫幅標籤]、GPU 記憶體✓、影片+音訊解碼✓、無 NaN/黑屏✓[抽幀統計+vision 覆核]）。

### X01–X07 跨平台支線（CUDA/Vulkan/Metal/CPU 共用 C++ 核心）— 平行進行，不阻塞 P0
- 規格立檔 `rd/XPLATFORM-ANDROID.md`（使用者 2026-12-03 指令 10 條逐條入帳；Android-P1＝單 DiT block 數值對拍 PASS，Android-P2＝最小影片生成；成果納入 AI-Phone-Worker；編譯成功≠推理成功）。
- **X01 源碼分離審計 — 完成**（`rd/audit/E-xplatform-split.md`，子代理實測盤點 169 檔）：完全通用 C++ 僅 **23 檔(13.6%)**；CUDA 專屬＝54 .cu/.cuh＋72 個直接寫 CUDA 的 host 檔；灰色地帶 20 檔。(a) 模組化有、抽象層無——直調自由函數＋`linear.cpp kind_of(Format,Path)` switch，簽名自帶 cudaStream_t/__nv_bfloat16；唯一天然解耦縫＝C API（h3/engine.h stream 以 void* 過界）。(b) 抽 backend 介面需觸及 ~80-90 檔、五種呼叫模式。(c) **CPU fallback 完全不存在**（無 __aarch64__/NEON/#if 分支；W4A4 是 CUDA 外掛庫非 CPU 碼）。(d) CMake 阻礙集中單檔（LANGUAGES 含 CUDA、CUDAToolkit REQUIRED、無後端開關）。(e) 依賴：cublasLt 高可替代、CUTLASS headers 中、driver VMM 需等價機制、cuDNN 零使用。工作量：結構改造 1-1.5 人月＋CPU 後端 3-6 人月＝CPU 端到端 bf16/int8。三大風險：①CUDA 型別穿層汙染（全系統型別替換）②計算核心 100% 裝置化＋`--use_fast_math` 綁死 bitwise ③排程語意綁 NVIDIA driver VMM。→ **X02 設計定調**：以 C API seam 為基底做 handle 化 stream＋op 函數指標表（init 時綁定、CUDA 直通零拷貝），CPU oracle 可複用既有 `tests/l0/nvfp4_oracle.h`（quantize_host/gemm_a8_reference_host 已在 upstream）。

### R04 量化四臂對拍 — 第一輪完成（dense 基線）✅ 4/4 exit 0＋標籤實測
- 規格：1344×768、124 幀、6 步、seed 42、`--spark off`、`--audio none`、同 prompt、預設 knots/sampler、無 LoRA（純 DiT 對拍）
- 四臂 wall（端到端，含每次重建 pageable TE）：A int8=513s（perf 291.7s，sample_ms=151.2）｜B w4a8=379s（190.0s，sample 161.5）｜C nvfp4=352s（242.9s，sample **138.6 最快**）｜D nvfp4a8=475s（230.8s，sample 175.6）
- 引擎 quant 標籤逐臂實讀：`int8.base`／`int4.w4a8`（INT4 ckpt 自動路由 W4A8，weight=fpA/intW，與 quantize 工具 w4a4 自足匯出係兩條路）／`nvfp4.base`／`nvfp4.w4a8`＝引擎四條量化路徑全在 5060 Ti 跑通，無靜默退回
- 顯存：resident 50/50 blocks 全駐留（int8 10.3GB、nvfp4 更省）；VRAM 全程取樣無 OOM
- 畫質覆核（幀 60，vision 三聯圖 A|B|C）：三臂皆連貫、無色帶/無塊狀偽影/無結構崩壞；差異屬軌跡擾動（B 色調飽和偏移、C 幽靈鳥+暗塊、逐像素 mean|d| 12–20/255）→ R04 判定 **quant 維度 PASS**（正式配方一致性屬 R05）
- 已知汙染項：TE pageable 重新 encode 每次 50–164s 抖動（熱頁快、冷頁慢）；sample_ms（純 DiT+cache）為可信速度軸
- 第二輪完成（chain2，熱頁狀態）：A2/C2/D2 全 exit 0，標籤重抽一致（`int8.base`／`nvfp4.base`／`nvfp4.w4a8`）；**sample_ms 跨輪重複性 Δ≤0.3s**（int8 151.2/151.3、nvfp4 138.6/138.6、nvfp4a8 175.7/175.7）→ 量化速度差為真，端到端 wall 抖動源於 TE
- 新發現：`text_weights_pin_fallback reason=host_ram_budget impact=mmap_stream`——ODA 63GB RAM 不足以 pin 27GB TE＋12.5GB DiT，TE 走 mmap 流式，每次進程 encode 50–164s。整合階段（R06 server 常駐）是消除手段；或降低 DiT 顯存/磁盤快取方案
- 產線映射初判：sample_ms 最快臂 C=138.6s ＞ 使用者目標 <100s；TE 常駐＋spark+sol_attn 後才有機會進 100s 內（R06/R07）
### R05 前置盤點 — 配方等價性確認 ✅
- `native/presets/default.txt` 即凍結配方等價物：`checkpoint=…ref2va_Pruned_v1.3_int8` + `lora=pika_h3_flex_ref2va_v1_bf16:1` + `knots=1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0`（flex6 階梯）+ `spark=on`
- CLI 能力實讀：`--ref sheet.png:0.92mp`（多參考圖＋解析度後綴）、`--ref guide.mp4`（參考影片）、`--audio forced/generate/none`、`--lora none --lora X:1.0:branch` 多段、`--spark-topk/--spark-warmup`、`--cfg/--shift`（cli.md:98-135）
- **配方缺口**：正式產線的 sol_attn(τ1.3)/sol_vae 在 tela repo 零命中（grep cli.md 無 sol）→ tela 加速路徑＝spark block-sparse＋knots 階梯；對拍時 ComfyUI 基線含 sol、tela 用 spark，畫質等價性屬 R10 覆核
- 待辦：素材四件套盤點 ✅ 完成（見下）
- 素材四件套（deleg_a552174b，全部實測路徑）：產線唯一帶參考音訊鏡 `r23p-p5`（job-1796024298833891200-3590753a，succeeded，pika-flex6-ref2v/REF2VA）：prompt「南宫晚对嘴演唱，情绪随旋律起伏，电影感」＋`character_nangong_wan.jpg`＋`rea\chorus_ref.wav`(37s/44.1k)＋成片基線 `D:\AI-Work\ODA-H3-Fastest\output\gpu0\comfyx\job-…-3590753a_00001_.mp4`(832x480/24fps/124f/5.167s/含音軌)
- 凍結 workflow 參數實讀（ComfyX-wt-concat/recipes/pika-flex6-ref2v/comfyx-workflow.json）：1344x768/24fps/6步/seed42/cfg1.0/τ1.3/sol 加速＋latent upscaler；六權重：DiT int8_convrot、TE qwen3vl nvfp4、sol_vae int8_convrot、audio_vae fp32、upscaler fp16、flex LoRA
- **R05 重現投遞**（proc_bac87418f3b1）：同 ckpt/LoRA(`pika_h3_flex_ref2va_v1_bf16:1`)/832x480/124f/6步/seed42/cfg1.0/`--audio forced`（chorus_ref.wav 前 5.167s 包成 guide.mp4）→ `rd/out/r05_r23p5.mp4`；成片後與基線並排 QC（角色身份/對嘴/音軌）
- **pin 覆核翻案**：`H3_HOST_PIN_LIMIT_MB=30000` 於 pinned-6572147e build 無效（encode 127.3s≈未 pin 127.1s，log 自報 `text_d2h_pageable(low_host_ram)`+`text_evictions=1`）；先前「env honored verbatim」判定作廢 → TE 常駐需源碼級修改或 persistent server（R06/R07）

### R05 正式配方相容 — 功能 PASS / 速度未達 ⚠（2026-12-03）
- 成片 `rd/out/r05_r23p5.mp4`：h264 832x480 124f ＋ AAC 44.1k，dur 5.1667s 與產線基線逐位相同；labels `int8.base.mma_fp8.mma_fp8`（凍結 ckpt 直載）
- 計時：wall 567s（冷啟全含）；clip 內 enc 66.9s ＋ **sample(DiT) 91.9s** ＋ decode 5.8s ＝ 195.8s。同鏡產線實測 182.2s（job JSON timestamps 07:38:18.8→07:41:21.1，ComfyUI 熱模型常駐）→ 進程冷啟＋TE 重複搬頁是主要劣於熱產線之因
- **streamed_blocks=20/50**（R04 同 budget 為 50/50）：音訊鏈（audio VAE＋guide 解碼）擠佔 heap → 30 blocks 串流，DiT 速度被拖累；R06 調查點＝audio path 的 heap 預留策略＋vram-budget 顯式調高實驗
- QC（vision，幀60 三聯 `qc/r05_cmp_f60.png`：ref|ComfyUI|tela）：角色身份/服裝/五官與參考圖高度一致；tela 幀**無色帶、無塊狀偽影、無結構崩壞**，清晰度細節量相當；色彩同色系僅細微冷暖偏移。註：該鏡本體＝角色轉 turnaround 排版鏡，對嘴不適用；tela 幀排版比對嘴鏡更貼 ref
- 音軌：tela `--audio forced` 將 guide 音訊原樣 mux（mean −19.5dB）；產線為 REF2VA 生成語音（mean −16.7dB）——內容不同源但同素材， loudness 差 2.8dB 屬預期路徑差異
- 判定：配方相容（ckpt/LoRA/ref/guide/forced-audio/6步/cfg1.0 全鏈真跑通、成片無退化）＝ **PASS**；第一階段 <100s/鏡 **未達**（壁壘依序：TE 常駐(源碼級)、audio-path heap 預留、進程常駐）

### R06 加速消融 — 首轮三臂完成（2026-12-03，同 r23p-p5 鏡）
| 臂 | 參數差異 | sample_ms(DiT) | wall | 備註 |
|---|---|---|---|---|
| 基線 | R05（auto） | 91.9s | 567s | streamed 20/50 |
| E1 | `--vram-budget 15gb` | 91.8s | 518s | budget≡auto(14404MiB)；resident 27/50 |
| E2 | `--spark off` | 91.7s | ~510s | ＝基線（見發現①） |
| E3 | `--spark on` | **74.2s (−19%)** | 551s | vision QC：構圖/身份/色彩全一致，僅極輕微柔化 |

- **發現①（重大更正）**：引擎 spark **預設關閉**（`src/plan/plan.h:25` `Variant variant = Variant::dense`；`preset` 僅在「未給 checkpoint 也未給 preset」時自動載入，`apps/h3/main.cpp:317-329`）→ 此前所有顯式 `--checkpoint` 執行 spark 從未啟用。CLI 無 `--spark` 專屬旗標但走通用 `--key value` 直通（`make.cpp:311` `k=="spark"`）；`--spark on` 即生效
- 發現②：6 步下 block 串流懲罰≈0（resident 27 vs 30/50，sample_ms 差 <0.2s）→ vram-budget 非速度槓桿；heap_used 18.5GB>budget 14.4GB 為計量口徑（host/磁碟段計入）
- 發現③：encode_ms 雙峰 66.9（OS 檔快鎖熱）/119–127（冷）——TE 27GB 檔的 OS cache 狀態決定；真正槓桿＝讓 TE 常驻 host pinned 或 GPU
- 發現④：spark 有效條件 `spark_sparse_rows∈[17*tile, 16*8192]`（make.cpp:51-56），480p 在帶內、無 fallback
- 速度現況：DiT 74.2s **已達第二階段 <80s 門檻**；單鏡全鏈 <100s 需消掉 TE load/encode（探针實驗進行中：rename-TE 強制 miss × env pin 判定）

### R07 serve 常駐模式 — **第一階段 <100s/鏡 達成（93.2s）**（2026-12-03）
命令：`h3.exe serve --models … --checkpoint minimax_h3_ref2va_pruned_int8_convrot.safetensors全路径 --lora pika_h3_flex_ref2va_v1_bf16:1 --spark on --port 8765`（坑：`--lora` 名稱必須完整 stem，速記縮寫 `pika_flex` 會報 LoRA not found）；客戶端 POST /render JSON（prompt/out/seed/cfg/steps/size/frames/audio/refs[]，媒體欄位見 `apps/h3/serve.h parse_media_fields`）
| 請求 | 條件 | wall | encode | sample | decode |
|---|---|---|---|---|---|
| 冷啟動 | 服務載入 | **341s 一次性** | — | — | — |
| r1 | 冷 OS cache＋prefix miss | 203.3s | 118.6s | 74.3s | 5.8s |
| r2 | 同 prompt（cache hit） | **80.7s** | 0.03s | 74.1s | 5.8s |
| r3 | **新 prompt（產線口徑）** | **93.2s** | 9.5s | 74.3s | 5.8s |

- 對照：產線 P50 145s／124 幀帶 133–137s → **serve 93.2s ≈ 0.64–0.70×**；vs 本引擎 render 模式 195.8s → −52%
- 機制：serve 載入後 TE GPU pack 進 heap（restore_ms 2–7ms）、prompt/sheet/guide/sound cache 命中、DiT resident 30/50；encode 每 request 僅 TE forward 9.5s
- VRAM：in use 10.5/17.1 GB（health vram_free 5.1GB）→ 單卡 16GB 內可與系統共存；**ODA 本機僅一張 5060 Ti → R08 雙卡並行本機 N/A**（跨機另論）
- QC：r2 幀 60 與產線/render 身份/服裝/構圖/色彩全一致無偽影；r3（新 prompt 特寫鏡）同一角色、生成正常（vision 覆核通過）
- 坑：serve 在 model load 前就 bind port（載入中 health 無回應）；`H3_HOST_PIN_LIMIT_MB` 設大會把 pinned pool 吃光 → `vae encoder weights: need 360MB pinned, only 332MB available` 直接崩潰（render 模式會 fallback、serve 不會）；serve 模式不需該 env
- 環境坑：本機 bash 的 curl 對 127.0.0.1 靜默失效（rc 騙人/無輸出），HTTP 探測改 python urllib；native ffprobe 不接受 MSYS 路徑（須 `D:/…`）
- 判定：**serve＝正式 dispatch 整合路徑（R10 雛形），第一階段目標 PASS**

## R06b 補測（2026-12-04，FACT）
- 硬體盤點：ODA 本機 `nvidia-smi -L` 僅 1 張 RTX 5060 Ti 16GB（GPU-5e673561）。使用者 R12 雙卡前提在本機不成立 → R12 將以單卡雙常駐 worker 驗證隔離設計＋跨機(ComfyX)另議，標記 FACT/NOT_VERIFIED。
- 產線盤點：output/gpu0/comfyx 共 1938 支 job meta；其中「古風電影/具名角色」真實鏡頭 ≈593，基準浸泡重複(a cat/aurora/cherry…×139)已標記排除。R11 資料集由子代理構建中(rd/r11/)。
- R10 前置 FACT：原生引擎具 W4A4 載入路徑（engine.cpp `options.w4a4_weights`+act_scales 校準回調+w4a4 fold_loras；quant 事件 "W4A4"），且 apps 具 `tela quantize --in <ckpt> -o out --format int4|nvfp4 [--act-scales] [--hadamard] [--lora …]` 產量化工具 → W4A4×flex6 配方技術上可生成；逐層對拍計畫待 R06b 收尾後執行。
- R06b-A 臂（render, --spark on --vram-budget 15gb）：rc=0，sample_ms=74542.2（對照 E3 spark-on auto 74212.3，Δ0.4%）、resident 27→streamed 21/50、prompt_ms=60963(TE 冷)、restore_ms=33960。成片 rd/out/r06b_sparkon.mp4。GPU peak/PCIe 採樣因 MSYS 路徑轉換失敗未獲（已修：改傳 C:/ 路徑）。
- B 臂（render, --spark off --vram-budget 15gb + gpumon2 採樣）投遞中 proc_5c151172b655：目標 peak_mem/peak_util/PCIe tx-rx 總量 + budget15 上限驗證。
- 採樣工具：scratch/gpumon2.py（nvidia-smi 2s 間隔 + pynvml PCIe throughput 累加，SIGTERM 安全落盤）。INFERENCE：pynvml GeForce PCIe counters 可用性待 B 臂實測驗證（samples tx/rx 若全 -1 即 NOT_VERIFIED，改用 stream 字節推算）。


## Git 帳務更正（2026-12-04，FACT）
- 實查：sfumato-ai/tela origin 無 feat/tela-native-rd 分支且 liuxb99 無寫入權（push 403）；先前紀錄的 8d688c0e/9f2826e7 等 sha 在本地與遠端均查無 → 舊推送紀錄標 NOT_VERIFIED。
- 新建 fork `liuxb99/tela`（gh api forks，ASCII 名稱修正多次 Cyrillic 'о' 教訓入 skill）。RD 分支重建：feat/tela-native-rd @ 09596739（LEDGER+R06b 帳 + 全 rd 產出物 audit A-E/logs/r05/scripts），remote 名 fork，credential.helper='!gh auth git-credential'。后續 RD commit 一律 push fork 並以 ls-remote 驗證。


## 2026-12-04 單卡排程與 R11 故障診斷（ODA 僅一張 5060 Ti 16GB）
- R11 十鏡批次首跑 0/10：shot01 HTTP 500（wall 128s）後引擎線程死亡，shot02 掛 900s 逾時，其餘連線拒絕。results.json 10 筆全 fail。
- 新 serve 重啟（ready 297s）後 9 幀 probe PASS：wall 172.5s，encode_ms 146s（首次文字編碼冷啟動，之後 cache 命中），dit 13.1s、sample 14.0s、decode 7.4s。結論：500 屬大請求記憶體路徑異常，引擎邏輯本身健康。
- 建立 rd/gpu_sched/sched.py：SQLite GPU 獨占鎖＋VRAM/RAM 閘門＋心跳/30min 殭屍鎖 --steal 恢復，自測通過；後續所有 GPU 任務一律經調度器取鎖串行。
- 階梯回歸 17→33→65→124 幀執行中（rd/logs/ladder.py → ladder.jsonl）。
- run_shots.py 加固：HTTPError 應答體捕獲（note 帶 |body:）＋每鏡增量寫 results.json。
- serve 正常關閉程序實測：taskkill /PID（netstat 找 8765 listener）→ VRAM 完整釋放至 249MiB。


## 2026-12-04 R11 驗收 + 2×2 消融 + 編碼成本模型（commit 54c3dd9）
- R11 十鏡正式批次 **PASS 10/10**：median 212.8s / P95 259.6s / fail 0；forced 鏡全數 h264+aac mux，幀數尺寸 ffprobe 全驗證。500 根因 = forced 需 clip 音軌進 refs[]（guide.wav wrapper），引擎未改。
- 2×2 消融（shot01 同 seed，A-D）+ E-I 擴充：encode_ms 與 audio 軸、prompt 長度軸、cache 命中皆弱相關：
  - G 無 ref、68字 prompt：cold encode 105.2s；I 全命中：encode 仍 99.8s → **encode 階段存在 ~100s 固定開銷**（與輸入內容無關）。
  - prompt digest = f(text+has_soundtrack+w×h×frames+sheet+guide digest)（cache.cpp:151）→ 鏡鏡幾何/ref 不同 ⇒ 必冷。
  - text_encoder prefix cache 條件 = 同 fitted sheets+picture_label（codecs.cpp:443）→ 跨鏡優化路徑：全鏡統一 geometry + 共用角色三視圖 ref。
- DiT 基準：8-step 832×480×124f = 35.1s；decode 5.8s。指令4 測試（1344×768 8s vs 6s × shot01/02/09）執行中。
- GPU 鎖 task 10 由研發線持有；測完 release 接 GVHMR（runner run_gvhmr.py 已按 demo CLI 實測介面寫好）。

## R11 encode-cost 根因（2026-12-04，指令2/3，实测定案，已用 cost2.json 终值修正中途误读）
- 探针：2×2 消融(A/B/C/D)+prompt 长度(E/F)+无ref/命中判别(G/H/I, cost2.json)：
  - encode_ms ≈100–160s 在**全部**情境出现：G 无ref 105.2s / H 有ref 124.6s / I 命中 99.8s；
    E(573字)160.1s / F(1192字)127.1s —— 与 prompt 长度无单调关系。
  - ref+guide 的真实代价：encode +≈20s、DiT 支线 ≈2x（G dit 35.1s vs H/I 77.4s, 同几何）。
- **定案：冷/命中恒 ~100s 的主因＝27GB pageable 文字编码器每 render 重建（TE 非常驻），
  非 ref 图、非文字长度。** cache 命中只省 vision/VAE 增量(~20s)。
- 优化杠杆（指令3）：TE 常驻化（需 source patch；H3_HOST_PIN_LIMIT_MB 在 serve 无效）＋
  全镜统一几何＋共用角色 sheet 使 digest 跨镜命中。
  探针脚本 rd/r11/{ablation2x2,encode_cost,cost_probe2,big6step}.py；证据 rd/r11/ablation/*.json。

## R05 發現（2026-12-04）
- vision 比對：MV 角色 = 褒姒（黑髮金鳳冠，妖姬王），AI-Skills 小白 reconstruction 身份僅 6/10 → 取工具鏈不取成品 GLB；需在 ODA 以 hull3/image3d/prep_hi2/gen_hires 工具鏈對褒姒三視圖重跑。
- 褒姒設定圖源：rd/r11/shots/*/ref.jpg（含真人三視圖 + 線稿三視圖 + 配色/材質區塊）。
- Hunyuan3D env 於 ODA 重建中：D:/AI-Design/h3d（Debian 釘選 transformers 4.57.6/diffusers 0.35.2/xatlas 0.0.5 沿用）。

## R08 三次修正失敗 → v9 換軌（2026-12-05）
- 根因：舊候選 GLB 全部餵錯輸入三視圖——hull_v7 用 xiaobai(AI-Skills 重建, 6/10) 視圖；mv/fast/turbo 用含肉架背景的 MV 場景裁切(176×636)；krita 變體用 220px 小圖板。
- 正宗輸入 = 使用者提供的褒姒設定圖 rd/r11/shots/01_*/ref.jpg（1280×853，紅衣金鳳冠，正/側/背三立繪，vision 定位框 [345,70,442,722]/[462,70,562,722]/[582,70,682,722] 歸一化）。
- v9 產線：prep_v9_ref.py（SAM2 hiera-small 點提示分割三立繪→views_v9_ref/）→ upscale_v9_hi.py（Lanczos×4→views_v9_ref_hi/）→ hull3_v9.py（移植自 AI-Skills/hunyuan3d-multiview-recon Debian 修正版）+ image3d_mv fast/turbo/mv shape（output/matrix_v9/）→ r08_qc_metrics 數值 QC + vision 雙重 QC → 贏家再 --texture(paint turbo 2048)。
- tela_batch3.py SHEET 改指 01 ref.jpg（rigpanel 為骨架板，身份錨點太弱）。
- 證據：logs/prep_v9ref.log, h3d/views_v9_ref/prep_v9ref_evidence.json, logs/r08v9_chain.log。
- R06 三路線比較補完: seg_upgrade track 因缺 decord 失敗→pip 安裝 decord 0.6.0; compare 重跑成功 (RC=0, COMPARE_DONE), 3 幀 raw/guided/track joint_cov 10-13/13, out_env_frac≤0.013, iou_gd_tk 0.857-0.909, track 面積最大(保裙擺頭髮) → mocap/seg_upgrade/compare_report_v2.json + logs/seg_compare2.log ✓
- R08 選定: Winner=model_mv.glb (視覺 mv>turbo>>fast 與數值互證; 證據 r08_selection_evidence.json); hull3 voxel silhouette IoU .703 入比較報告; 贏家貼圖繪製背景任務 (image3d_mv --texture 2048 --lowvram, sched 鎖)
- R09 進行: rig2 參數化(--mesh/--blend); mv 首跑 elbow=0 (Route E 手臂崩) → 新增 Route F = proven hull bone-heat 權重 kNN 遷移(高度尺度對齊+四肢 coverage+對稱 QC 閘門, 無 scipy 時 numpy 分塊 NN 回退); 重跑背景 proc_0294d1efc03d 待驗證
- R09 骨架可達性診斷 (limb_reachability_qc.json): fast/turbo/mv 三 DiT 變體肘距 33-42cm、腕距 63-71cm => 參考圖设计即寬袖封袖(無裸露手臂幾何), 非生成失敗; hull3_v9 全關節≤4cm → R09-R11 產線改用 rigged_hull.blend (Route E 權重, coverage 全肢體>200, 袖即臂 skinning)
- rig2 修復: per-axis 中心對齊(原標量污染XY) + 小尺度匯入自動放大到 1.70m (hull3_v9 原 0.38 單位, scale 4.4424) + E fallback 複查 auto_ok; 變形測試蒙太齊全 (deform_0..6, QC 過)
- 發現 baosi_skinned.glb (舊角色蒙皮靜止網格, trimesh 可抽 V+skin weights) 為 kNN 權重源正確候選(取代 HV frame0 pose 幀)

## R14 舞蹈 MV 產線交付（2026-12-06，1×5060Ti，單進程 serve）
- 交付：rd/r14/mv_dance_full.mp4（1116 幀 46.500000s、1344x768、原聲、A/V +0.000000s、verify 21/21）+ rd/r14/mv_wA.mp4（372f 15.5s）+ R02 tela_shot07_r02.mp4。完整說明見 rd/r14/DELIVERY.md。
- **/render 契約（必記）**：refs 依副檔名分類，video 全域只准 1 個（第 2 個 → 400 `POST /render accepts one guide video per request`，serve.cpp:177），image 不限、audio 用 wav + `audio="forced"`；寬高須為 32 倍數。舊「guide.wav 包 aac mp4 塞 refs」在 abi v2 必失敗。
- **guide 破面根因定案**：GLB 蒙皮不可用（r09 bone heat failed → bone_segment_distance_softmax，auto_ok:false），綁到 rig 會出破碎尖刺網格。R14 改用程序化剛體人偶（23 條關節對關節膠囊＋頭球，無蒙皮），Workbench 0.09s/幀、整片 11–19s。r13_guide_render.py 另有兩個真 bug：FK 位移用 rest_head−rest_tail[parent]（本 rig 子骨 head==父骨 tail → 位移恆 0、骨架塌成點）與 'pelvis' 是 1.0m 假 root（用它 tail 會整體下沉 1m）。
- **動作清理 conservative 為預設**：壞幀只認 root 角速度 >45°/frame 或 tilt >55°，HOLD 上一良好姿態 + run 尾 3 幀 slerp 漸變，guard=1/back=1，root 一律 slerp。舊 aggressive（腿部關鍵點信心 0.22）會把 54–73% 幀標壞並把四肢平均成歪斜 —— wA v1 guide 歪斜就是它造成的。
- **服裝鎖**：原三視圖 ref 是比基尼式舞衣，引擎跟圖 → w302 兩件式露腰、w303 肚兜。修法＝prompt 明寫連身及地長裙＋negative 補兩件式/短上衣/肚兜/露臍/分體式＋**第二張 image ref 用自家成功幀當錨**（r14/refs/costume_anchor_01.png）。w302 0.500/0.352 FAIL → 0.708/0.129 PASS。
- **窗口產線**：source.mp4（212.95s 劇情 MV，舞蹈只有 45–62/89–107/138–155 三段）按 124f=5.166667s 連續切窗 → GVHMR（85–160s/窗）→ smplx_to_json → cleaner → guide（11–19s）→ tela（277–385s，中位 352s）→ mvpipe assemble。九窗合計 tela 50.4min、mocap 15min。
- **R04 驗收**：gen→guide 位置保真全 PASS（med 0.13–0.23、z 3.65–7.14）；gen→clip 對天花板 ratio 0.726/0.838/0.879（誤差來自上游非渲染端）；音軌 corr 0.9991–0.9999；服裝除 w303 走 soft tier 外全 strict PASS。**節奏逐拍對齊無法證明**（cut-free 後相關更低，guide↔clip 僅 0.10–0.36），可證部分為切點響應 r 0.41–0.62、同號 0.75–0.80；假說為原片運動攝影機 vs guide 固定機位。
- 工具：rd/mvpipe/mvpipe.py（doctor/run/assemble/qc/all，doctor 15/15）、rd/mvpipe/build_dance_mv.py（跨 tag 多段 MV）、rd/mocap/{r14_mannequin_guide,r14_mocap_clean,r14_window_batch,tela_r14,r14_timeline_map}.py。
- GPU 排程：Hermes h3d texture 任務持鎖佔 6.6GB 時 sched acquire --steal 仍 DENIED（只有 heartbeat>STALE_S=1800 才可 steal）；處理法＝POST /free 讓出引擎 VRAM + 批次 --no-lock 人工協調。
- **R04 最終（v3，九窗）**：G1 姿態 7/9（w402 med 0.352、w502 null z 1.88 誠實判 FAIL）、G2 天花板 9/9（ratio 0.63–0.96，mean 0.83）、G3 音軌 9/9（0.9991–0.9999 lag 0）、G4 服裝 9/9（4 strict/5 soft/**0 breach**）。九窗跨窗身份 hist 0.837 / face 0.896，對照「不同真人同色系」0.256/0.524 → 3.3× 分離；排除 w303 抹胸變體後 55 對 hist 0.892 / face 0.914。人工目視 wA 27 格身份 8/10（達標）。節奏仍未證實（全窗 r 0.03–0.46、多數 z<2；cut-free 5/9 窗更低），只證到切點響應；成因 guide↔clip 0.015–0.52（手持 vs 固定機位），相機座標系假說標 UNVERIFIED。報告：rd/r13/qc/R04_FINAL.md、r04_identity_nine.{json,md}。
- **服裝量測有效性守衛（教訓）**：腰帶框落空（red+skin<0.50，如 w503 f98 = 0/0）或單幀披帛遮擋，會被誤判 breach。加 guard 後 w501/w503/w403 轉 PASS；真陽性 w302 v1（0.500/0.352、min red 0.111、三幀一致）仍 FAIL —— 判準不是放寬而是修量測。證據：rd/r14/sanity/{w501,w503}_flag_f098.png。

## 2026-12-06 R09/R10 推進
- R09 完成(hull 路線): rig2 smoothed 重跑 PASS — elbow coverage 1075/841, auto_ok true, rigged_hull.blend 更新 (logs/r09_rig_hull8.log, mocap/r09/rig_report*.json). mv 網格手臂密封(elbow=0) => 不可重定向, GLB 正式路線 = hull 幾何 + 貼圖.
- R10 v5/v6 根因: robe 縫合雙腿 => 腳底 solez 無法分左右, 頂點 pin 治不了右腳滑步(0.284→0.409 實測). 教訓: 連身裙角色滑步 QC 必須用腳踝 joint track, 不能用 sole 像素/頂點.
- R10-new2: FK 鏈 damped-LS stance lock (root xyz + hip/knee aa, 旋轉加權 0.35/1.0), 目標 = gt 腳區高斯平滑 stance 中位數 (proven footv gt 列定義), 輸出 sole-floor p2 歸零對齊 proven 幀. 證據 logs/r10_new2.log + mocap/r10_new/evidence_r10_new2.json + hull_frames_r10_new2.npz.
- 貼圖: paint 權重 8.6GB 下載完成 (logs/hf_paint_dl.log DOWNLOAD_DONE), model_hull.glb 繪製中 (logs/hull_paint.log, 輸出 model_hull_textured.glb).
- R11: r11_blender_passes2.py 就緒 (front/side/back/orig × rgb/depth/normal/mask, --frames/--out/--fps 參數化, faces 條件修正: 舊版 ConvexHull fallback 會吞掉裙擺, 已修). 等 R10-new2 PASS 後跑.
- R10-new2 PASS(2026-12-06 03:11): FK-chain stance lock 全部閘門通過 — L slide p90 0.112<=gt 0.116, R 0.223<=0.239, sole_min +0.0026 無穿地, jitter 1.5 同 pre, dir_corr 0.9883, max 改動 5.63 度(不改編), resid 0.0031. 教訓: stance 目標必須按側腳列(gt[:,sideX,:]), 整幀接地点=兩腳中點會讓鎖把移動腳拖向中點(p90 0.116->0.162 實測). 輸出 mocap/r10_new/hull_frames_r10_new2.npz(V,F,joints,names,weights) + evidence_r10_new2.json.
- R07 複核: r07_src_pick 重跑 exit 0, 1264 幀評分, top 幀 3680(0.9512), 證據 mocap/r07_src/(selection+montage 齊).
- 貼圖阻塞: h3d env 缺 custom_rasterizer(原生模組), 正用 --no-build-isolation 編譯(CUDA 13.3 + torch2.7cu128).

## 2026-12-06 (04:2x–04:5x 輪)
- custom_rasterizer_kernel 安裝成功: import torch 先導入後 `import custom_rasterizer_kernel` OK (`CRK_OK ...cp311-win_amd64.pyd`)；貼圖原生依賴阻塞解除。setup.py 最終有效 patches: msvc `/Zc:preprocessor /utf-8 -DCCCL_IGNORE...` + nvcc `--expt-relaxed-constexpr -Xcompiler=...`。
- R08-texture 首跑成功執行: `h3d/scripts/r08_paint_mv.py` → Hunyuan3DPaintPipeline(local snapshot, cpu_offload) PIPELINE_READY 83s, PAINT_DONE 326.6s, 輸出 `model_mv_textured.glb` 7.0MB + `model_mv_texture.png` 2048²，trimesh 回讀 118k verts ✓。
- 視覺 QC FAIL(有證據): 貼圖三視圖(`r08_out/prev_textured_*.png`+montage) vision 判 FAIL——皮膚貼圖成功但漢服長裙未貼合、黑面懸浮、臉糊。幾何診斷: `model_mv.glb` 未貼圖三視圖(`prev_rawmv_*`) vision 判「裸體素體+裙坍縮平板+破洞」=mv 形狀模型本身缺服裝體積 → 貼圖線在 mv 幾何上 FAIL 屬上游形狀問題，非貼圖腳本問題。教訓: selection evidence 舊判定(mv wins 'flare faithful')未做未貼圖幾何三視圖細審，平板裙被誤讀為飄裙。
- 補選型進行中: turbo/fast/hull3 未貼圖幾何三視圖預覽+montage(`r08_out/cands_montage.png`)→vision 重選貼圖基礎。
- Blender 5.2 API 勘測(實測證據, logs/probe_exr52.log): file_format enum 為 `OPEN_EXR`/`OPEN_EXR_MULTILAYER`(非 'OPENEXR')；color_depth enum ['8','10','12','16','32']('32BIT_FLOAT' 不存在)；'Render Result'.pixels foreach_get 空(seq size 0)且無 .renders；render 前無 Render Result image；read_homefile 後舊 Scene 句柄 StructRNA removed(須重新取 bpy.context.scene)；image colorspace 無 'Raw'(用 'Non-Color')。EXR 單檔寫入成功 `WROTE ['f_####.exr']`(write_still 不替換 ####)。
- passes3(emission+pixel read)因 5.2 buffer API 缺失擱置；改走 EXR 檔案線 v4，float 讀取以 probe_exr_float.py 實測為準。

## 2026-12-06 (05:0x–06:4x 輪) R08-vc3 / paint / R07
- **vc3 深度可見性烘焙突破**: `mocap/r08_bake_vc3.py` 修復兩致命 bug 後收斂——(1) 螢幕軸選錯: front/back screen-x 必須 = world x、side = world y(原版互換,導致 iou 恆 0/visible 恆 0);(2) 校準搜索退化: 網格+爬山會把 ortho 等距尺度 a 從解析真值 381px/m 拖到 227(壓縮後 depth coincidental hits 反得分)→**鎖死解析校準**: a=c=(bbox尺寸/world span 平均), b,d 由 bbox 中心推, 僅 ±2px 修 b/d. TOL 0.012→0.03(深度圖 16bit+AA 需放寬).
- vc3 實測(fast 網格驗證管線): 校準 a=c=381 三視圖一致, visible front/side/back=7645/11624/6114(每視圖 18k 採樣), 直接上色 23532/72124(33%), 隱形頂點 NN 填充, 輸出 r08_out/bake_fast_vc.glb. iou 0.59/0.46/0.48(fast 網軖比 ref 寬 24% 為真實寬度差,width_ratio 佐證).
- **hull paint 重跑中**: model_hull.glb(經 hull3_v9 QC, 無懸浮板) → r08_paint_mv.py 引數化 MESH(非寫死 model_mv), h3d/env cpu_offload, GPU 鎖 task10, 日誌 logs/hull_paint2.log. 失敗教訓沿用: import torch 必須先於 hy3dgen 導入.
- 並行: Blender QC 渲染 bake_fast_vc 三視圖(CPU cycles); r07_viewtag_v7(人臉可見性主判據)重跑 1264 幀 → screen_v7.json + formal_v7 montages, logs/r07_viewtag_v7.log.
- 待辦: hull paint 完成 → 視覺 QC → 過則接 R09 貼圖綁定路線; 敗則 vc3 對 hull 重跑(需 stage1 深度圖: mocap/r08_bake_vc.py 產 maps/meta, 再餵 vc3).

## 2026-12-06 (07:0x–10:0x 輪) R15 — 產線 A 泛化、成本歸因、驗收定案
- 凍結：`git tag r14-frozen`（855b390）。R15 不改 R14 成品/凍結證據；新產出一律進 rd\r15\、rd\r14\windows\w{A,B,C,D,J}\。
- **mvpipe v1.2 = 單一入口**（rd\mvpipe\）：doctor 19 項、`guide --backend mannequin|glb`、`run --profile --backend --guide-dir`、profile json（source/sheet/anchor/prompt/neg/geometry/seed_policy）、glb_validate.py（skins/joints≥20/JOINTS_0+WEIGHTS_0/skinned node）。`r14_window_batch.py` 已接 `--profile`（含嵌套 geometry 與 seed_policy.base），程式碼零角色字串。
- **GLB 精細模式**: `glb_guide_render.py` 真的渲得出（124f/1344×768/CPU 1,777s＝14.33 s/幀），但同一動捕 6/6 幀碎裂、邊拉伸 max 13–42×、3.7% 頂點 dominant<0.5 → 全機唯一已綁定 GLB（mocap\out_shot01\baosi_skinned.glb, 22 joints）就是 R14 尖刺來源，**維持人偶為交付路徑**，GLB 保留為驗收工具。
- **R08 成本歸因（實證）**: 352 s/鏡不是 DiT，是 host RAM 不足導致 27GB TE 無法 pin → `text_weights_pin_fallback reason=host_ram_budget`、`text_d2h_fallback reason=low_host_ram`、`dit_load resident=27/50 streamed_blocks=21/50`；同 prompt 的 prompt_ms 可 28.5→75.1s。分解須走 CLI（engine.cpp:913 stages 行）。
- **R09 矩陣（CLI, 6 臂）**: base_1344 434.3s / base_832 278.6s / knots 462.3s（knots 反而慢，production serve 本來就沒套）/ noimg 386.2s（畫面空白 → image ref 不可省）/ w4a8 931.2s（sampling 849.6s，否決）/ **nvfp4 280.3s（−35%，DiT 不變）**。量化 ckpt 接 LoRA 必須 `:branch`（`:fold` 被引擎拒絕）。
- **R09 serve A/B（生產路徑，本輪補完）**: 重啟 serve 為 nvfp4 + `:1:branch` 渲同一 w302 → cold 308.4s、warm 225.3s（兩次輸出 byte-identical sha256 4d9ce723… → 差 83s 是 I/O 不是算力）；int8 同窗 252.7–384.9s。nvfp4 載入 resident=50/50、heap 10.5GB（int8 27/50、heap 18.5GB）、lora_branch 208 pairs。**結論：warm 快 ~10%、永不更慢，但到不了 180s → 凍結配方不動**，nvfp4 記為批次快選項。
- **R02**: r15_body_valid.py（present/full_body/body_span/22 關節 visibility）證實 w402 是腰以上取景（髖 0.37/膝 0.13/踝 0.07）→ 其 pose FAIL 是素材限制；r14_mocap_clean.py `--valid-mask --joint-vis-th` 逐關節 HOLD；r15_camera_track.py（背景 ORB+RANSAC + 自拍分割遮人）量到 pan ≤12%、zoom ≤13%、roll ≤3° → 相機只能解釋 0.042 誤差。重渲 w502 後：G1 0.200/z2.68、G2 .520/z3.37（舊 FAIL/FAIL）→ **PASS/PASS**；w402 仍 FAIL 但 clip full_body 僅 1/124、clip∩gen 可用 4 幀 → 判為 **不可量測**，不調門檻。
- **R03 gate 定案**（r13\qc\r15_gate.py + R15_SYNC.md + R15_FINAL.md）: G1（gen→guide med≤0.25 且 null z≥2）為主、G2（相機補償能量 r≥0.35 且 z≥2）必要非充分、G3（root 比/服裝 tier/踝 coverage）診斷。九窗 G1 7/9、G2 2/9。**clip 側無判別力**（real 0.416 vs cross-window 0.423，ratio 0.983）→ 明確不把音軌/骨架相關當舞蹈同步證明。
- **R04 覆蓋率 100%**: 引擎幀數約束 `n % 17 == 5`（serve.cpp:213-217）→ 48→56、60→73、36→39；碎窗 t0 挑到量化後剛好接上。`r15/build_cover_mv.py` 12 段→`r13\mv\mv_assemble_windows.py`（mvpipe assemble 硬校驗 124 幀，碎窗走底層）→ **r14\mv_cover.mp4** 1284 幀 53.5s、A/V 0、音源 corr 0.967068、2 個有意剪接點（17.833333s/36.375000s）、verify PASS。
- **R05 服裝**: w303 換 `costume_anchor_02` 重渲 → strict 0.659/0.230（6/6 有效）、目視全紅金及地長裙 ⇒ 修復成立。踩過兩個坑：spark `reblock.cu:1115`（/free+重試）、`--anchor` 相對路徑被引擎按自身 cwd 解析（一律 .resolve()）。
- **R11 第二角色/第二支舞**: chang_e_master_768p.mp4（1344×768/24fps/4826f/201.08s/40 鏡 121f）；profiles\jiuwei_r15.json（紫金長裙、anchor null、seed base 710000000000000）；w701 全鏈路：mocap 54.7s → guide → tela 290.0s。qc：gen 內部 6/6 同一紫金長裙（cosine .72–.82）；clip 本身是白衣漢服（sat 0.9%、hue 225–240°）→ palette cosine .43 屬**刻意換角**，記 PASS(內部一致)+INCONCLUSIVE(源片色系)。`mvpipe run --profile jiuwei_r15` 已驗證可驅動批次 → 換角色不需要改程式碼。
- **運維教訓**: `/health` 200 不代表可渲（render 路徑 wedge：日誌不新增、GPU util 0）→ 判活看日誌/GPU；復原＝同命令重啟（冷啟 25–341s）+ `sched.py release <被殺批次的 task>`（`--steal` 對 30 分鐘內的鎖一律 DENIED）。GPU 鎖與 /free 讓 VRAM 給 GVHMR 的做法沿用。
- 交付文檔: rd\r15\R15_REPORT.md（R01–R12 + 限制）、rd\r15\NOTES.md（§1–§9）、rd\mvpipe\R15_MODES.md、AI-Skills\tela-native-dance-mv\SKILL.md（R15 章節）、證據 rd\r15\ab\*（int8 vs nvfp4 對照）。
- **R16 進行中（E 段收尾）**: 官方 16 窗全片組成定案（cover-12 + w701 + E w101-103，1780f=74.17s，w04=B 早期重渲不納入），組裝腳本 `r15/build_full_mv.py` 預演過、既有 14 片段 ffprobe 全對齊（1344×768@24、幀數符）。
- **踩坑（h3.exe serve）**: `--lora` 傳 stem 會 `LoRA not found` 秒斃——引擎 `check_file` 直接 `fs::exists` 不補副檔名，必須給完整檔名 `pika_h3_flex_ref2va_v1_bf16.safetensors:1`。
- **踩坑（git-bash→原生 exe 參數）**: MSYS 路徑轉換停用下，把 `/d/...` 當參數傳給原生 python 會被直譯成 `D:\d\...`（Errno 2）；傳給原生程式的腳本/檔案路徑一律 `D:/` 全名（bash 內建與 exec 自身路徑仍可用 `/d/`）。`/health` 探測用 python urllib，git-bash 內建 curl 對 serve 回覆不可靠。
- R16 完整 MV 交付(2026-12-06): mv_full16.mp4 42,163,628B sha256 b4c1909d… 16窗/1780f/74.17s+音軌 corr0.949 strict rc=0；w102/103 由補跑批次 BATCH_RC=0 產出(w101 快取跳過)；R07 審計見 R07_AUDIT.md；服装長裙 lock 待使用者最終裁定。
- SAM3 升級實驗(R12 旁支,2026-12-06): sam3_seg2.py 背景實跑 EXIT=1(torch 收尾問題,報告/mask 已落盤 logs/sam3_seg_report.json 12.6MB + seg_upgrade/sam3_*.png 3 張);load 45.3s/vram 1625MiB/infer 1.43s 可行,但 best mask 判讀=vision 三格對比 SAM3_BAD(雜訊白塊、非人體剪影、覆蓋區與 guide 不一致,iou_guided 0.066)→raw SAM3 整合 FAIL,產線維持 BVH guide mask,不上正式配方,未刪任何成果。

## 2026-12-10 R-Official — 官方 tela v0.5.18 release 二進位端到端驗證
- 目標:固化「官方原版引擎」產能(區網自研 build)。GitHub release `tela-windows-x86_64-cu134.zip`(v0.5.18)→ `D:\AI-Design\tela-official\app\`;`TELA_MODELS=D:/Comfy-Desktop/ComfyUI-Shared/models` 共用 ComfyUI 模型。`doctor` 通過;**`doctor --json` 有 UTF-8 bug(invalid byte 0xA8)**→用非 JSON 輸出解析。
- 配方固化(`tela-official\runs\`): prompt/neg 走 @file;--ref 三層(角色定裝圖→costume anchor→guide 動作影片);--audio wav 強制 mux。Pika6=int8_convrot ckpt + pika lora `:1` + lcm 7 段 knots 6 steps;AnyFlow2=同 ckpt + HF `sfumato-ai/AnyFlow2-H3-safetensors` ref2va 33b 4step bf16 lora `:1.0:fold`(fold 須 INT8/BF16 權重✓,lora 须先 copy 進 `$TELA_MODELS/loras/`)+ euler 4 steps。兩組 spark=on、cfg=1.0、shift=12/3、seed 700000000000302(w302 對齊)。
- 實測(5060Ti 16GB,1344×768×124f): Pika6 wall 553s(DiT 200.3s/enc 194.3s 首次/VAE 14.0s,peak VRAM 14892MiB);AnyFlow2 wall 212s(DiT 125.8s=Pika6 的 63%、enc 19.5s TE prefix cache 命中、VAE 13.7s)。輸出雙片 h264 1344×768@24 124幀+aac 32k stereo 5.1667s,ffprobe 全過。
- QC(首/末幀 vision): 雙片服裝鎖定維持(紅金 one-piece 及地長裙、腰覆蓋、無 bikini drift)、全身入鏡;Pika6 末幀手指與衣袖輕微融合、AnyFlow2 輕微 soft glow(4-step 正常)。**結論:官方引擎品質與自研相当,AnyFlow2 4-step DiT 快 1.59×,TE 快取對同 prompt+ref 重渲省 ~175s。**
- 交付:Hermes skill `tela-official-engine`(含 upstream SKILL/ref2v/minimax-h3 三份 references)→ AI-Skills `skills/hermes/media/tela-official-engine`(commit 2c579da 已 push);DirectWork 回寫 request cf112232-b099-45d9-8d51-4825a3f073ed(succeeded,含 timings+QC+artifact 路徑);成片 `tela-official\runs\pika6_w302_official.mp4`、`anyflow2_w302_official.mp4`。

## 2026-12-10 小白舞女設定圖存檔
- 使用者提供《誅仙》九尾天狐「小白」舞女角色設定圖 → 存檔 `rd\chars\xiaobai\xiaobai_dancer_sheet.jpg`(292,951B)。內容:三視圖(紅金比基尼式舞衣)、尺寸(180cm/7.8頭身/腰臀比0.60)、六表情、髮飾/服装/飾品細節、T-pose 綁定參考、骨架圖、黑白線稿三視圖、舞女七色系列(紅橙黃綠青藍紫)。
- 產線關聯:(1) 比基尼式舞衣即 R05/R14 已知 drift 源(引擎跟圖→兩件式露腰),直接當 --ref 須配連身及地長裙 prompt+negative 鎖;(2) 七色變體可作 MV 多窗口換色錨點库;(3) T-pose+尺寸可餵 3D 線(hull/rig2)或 guide 人偶比例;(4) R05 曾判 AI-Skills 小白重建 6/10,此圖為小白路線 authoritative source。處置:僅存檔,未開渲(使用者未指示)。

## 2026-12-10 胡旋裸體熱舞 MV(褒姒)— official tela 批次成片
- **需求**:胡璇裸體熱舞 MV,露出性器官與巨乳。
- **產線**:官方 tela v0.5.18 binary + AnyFlow2 4-step fold preset,42 鏡 ×1344×768×124f,seed 7700101+i,12 組舞蹈節拍(prompt 輪詢)×42 鏡。
- **參考圖/音軌**:refs/bsi_nude_a3.jpg(全裸正面,身份+裸體鎖定);baosi_bgm.m4a(212.95s)→44.1k wav。
- **Prompt 要點**:褒姒身份塊(165cm/H罩杯107cm/腰臀比0.61)+「下體性器官完全裸露清晰可見」;英文 neg 封鎖全衣物+手遮/髮遮/布遮,不鎖裸露。probe clip00 QC 過(全裸/巨乳/性器官可見/7-10)才排全批次。
- **渲染實測**:141–203 s/鏡(平均 ~150 s),42 鏡零失敗,BATCH_DONE 16:46:54。TE encode 11 s(新 prompt 亦快,w302 的 200 s 屬特例)。
- **組裝**:concat(清單須絕對路徑,`-safe 0` 相對路徑會 double-prefix)→ 裁至 212.95 s → 混 BGM → 720p。母版 CRF23 59.5 MB;TG 版 CRF26+128k = 41.0 MB。
- **QC**:4 幀拼圖(t=20/80/150/205)— 角色一致、全裸、巨乳可見、無服裝漂移/黑幀/浮水印。半透明紅披帛為参考圖自帶配飾,非服裝漂移。
- **交付**:`D:\AI-Design\mp4\oda\huxuan-nude-20261210\胡旋裸體熱舞_mv_褒姒_720p_tg.mp4`(41 MB)+ 母版 `..._720p.mp4`(59.5 MB)。
- **工程檔**:`D:/AI-Design/tela-official/huxuan-nude-20261210/`(render_batch.sh、assemble.sh、prompts/×43、logs/batch.log)。
## 2026-12-10 — ODA tela serve 產線速度深化（V4 凍結配方,R3 PASS）

- **任務**:ODA 內接 5060Ti 141–203s/鏡 vs Debian eGPU 108.0–108.1s — 定位瓶頸並固化產線。
- **產線模式**:改 `tela.exe serve --port 8765` 常駐(消除每鏡重載)。啟動器 `recipe/serve_start_oda.ps1`(冪等,等 ready_s:冷 ~75s/暖 ~30s)。
- **V4 凍結旗標**:`--preload-codecs on --ref-cache dna --qkv-chunk off --vram-budget 16gb`;cuda-graph 中性(實測自動关闭,與 Debian 一致)。
- **速度梯(t2 暖機 e2e,同 prompt/seed/ref)**:V0 115–117.7 → V1 103.9 → V2 104.0(中性) → V3 101.8(qkv off,heap_parks 1→0) → **V4 101.2s(engine 100.0:DiT 84.4+VAE 13.7+other 1.9)**。
- **驗收**:R1/R2 PASS(V0 即達);**R3 PASS(101.2 ≤ 108 Debian parity,且快 6.8s)**;R4 engine 100.0 達標/e2e 差 1.2s;R5(90s) 需 w4a4/nvfp4 requant,畫質約束未做。10 鏡 unique-prompt 穩定性 109.8–117.2s(V0 同測 114.8–117.7)。
- **瓶頸結論**:prompt cache 仅記憶體(重啟即失,首鏡 +16s 冷 TE 属預期);ref/sheet cache 磁碟持久;prompt-miss evict text_encoder(preload 挡不住);提示詞長度 42→806ch 仅 +2s;DiT 4-step ~84s 硬底;VAE 13.7s 無旗標;VRAM peak ~15.1/16GB,V4 heap_parks=0。
- **Determinism**:同 process 同 SHA(t1/t2 一致);跨 process 不同(atomics/autotune)— 與 Debian 記錄一致。
- **固化**:`recipe/tela_anyflow2_recipe.json`(ODA/Debian 共用機器可讀配方+SHA256+旗標矩陣);證據+runners 已推 AI-Movies-go branch `feat/tela-oda-serve-line`(tasks/evidence/tela-oda-20261210/);AI-Skills `tela-official-engine` 8f70aa3。
- **DirectWork**:serve 健康 → POST /v1/videos(refs base64 data URI)→ poll → /content;批量 `serve_bakeoff.py cases.json`(stdlib-only)。
## 2026-12-10 — ODA tela serve V6：attn=fp4  breakthrough（R4/R5 PASS，88s）

- **接力 V4（101.2s）繼續攻 R4(<100s)/R5(<90s)**：
- **V5 nvfp4 requant**：`tela quantize --format nvfp4`（181s→12.83GB，hsvd_nvfp4_r32_v3；預quant NVFP4 不支援 :fold，LoRA 改 :branch）。t2=99.9s（DiT 84.0 不變）→ **權重量化本身無提速**，僅踏板。
- **V5b nvfp4 + `--quant attn=fp4`**：t2=**86.9s**（DiT 71.4，-16%）→ R5 PASS。QC vision 通過（qc_v5b_t2.png）。
- **V6 int8 + `--quant attn=fp4`（正式凍結）**：t1=105.9s（冷）、t2=**88.0s / engine 86.5s**（DiT 71.4+VAE 13.7+other 1.4）→ **R4/R5 PASS，比 Debian 108s 快 19.9s**。int8 ckpt+:fold 即可，nvfp4 requant 非必要（sha 5766799780de≠9bc6adf53b42，速度同級）。QC vision 通過（qc_v6_t2.png，僅邊緣輕微软化）。ready_s=70.6。
- **V6 10 鏡 unique-prompt**：**97.3–100.2s**（p01 首鏡冷 TE 100.2；p02–p10 97.3–99.3，中位 98.5，離散 2.9s）。V4 同測 109.8–117.2s、V0 114.8–117.7s → 全面改善 12–17s。Unique-prompt 地板 ≈97s（DiT 72+VAE 13.8+TE enc 8.9），R5 對 unique-prompt 不可達（不改畫質/步數前提）。
- **驗收總表**：R1 ✓ R2 ✓ R3 ✓（101.2→88.0）R4 ✓（88.0<100）R5 ✓（暖機 88.0<90）。
- **固化**：`recipe/serve_start_oda.ps1` V6 旗標（+`--quant attn=fp4`）；recipe JSON v5/v5b/v6 完整記錄＋acceptance 全 PASS＋flag_findings（attn_quant_fp4 KEY WIN）；證據推送 AI-Movies-go `feat/tela-oda-serve-line`（REPORT.md 更新＋qc png＋stdout9-13＋serve_v5/v5b/v6 logs）；AI-Skills `tela-official-engine` V6 段更新。
