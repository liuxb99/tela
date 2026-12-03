# tela 跨平台推理引擎支線（X01～X07）

> 支線定位：**平行研發支線**，不得阻塞 CUDA 正式產線加速（P0）。
> 最終目標：**共用 C++ 推理核心**，支援 CUDA / Vulkan / Metal / CPU 四後端。
> 使用者指令（2026-12-03）：所有成果必須實測，**編譯成功 ≠ 推理成功**。

## 需求清單（使用者原文逐條）

1. 審計 tela 源碼，區分通用 C++ 邏輯與 CUDA 專屬程式碼 → **X01**
2. 建立 backend 抽象介面，保留原生 CUDA 效能，不可因抽象化造成明顯速度退化 → **X02**
3. 評估 Android ARM64、NDK、Vulkan Compute 移植可行性 → **X03**
4. 優先研究 INT4、INT8、W4A4、分層權重載入及低記憶體推理 → **X04**
5. 建立最小算子測試與 CPU oracle，提供跨平台數值對拍 → **X05**
6. 建立 Android ARM64 單一執行檔交叉編譯流程 → **X06**
7. Vulkan backend 開發任務整理成可獨立執行的交接文檔，交由 Hermes-Debian 與 S24U dsh-go 接續 → **X07**
8. Android 第一階段：單一 DiT block 正確執行；第二階段：最小影片生成
9. Android 成果同步納入 AI-Phone-Worker
10. 所有成果必須實測，不得將編譯成功冒充推理成功

## X01 通用/CUDA 專屬代碼分離審計

判定方法：依檔案與符號層級分類 `native/src` + `native/apps`：
- **CUDA 專屬**：`*.cu`、`cudaMalloc/cudaMemcpy/cublas/cufft/__global__`、`cuda.h/cuda_runtime`、SM120 PTX、`H3_HAVE_SM120_ARCH` 條件塊
- **通用 C++**：純 host 邏輯、safetensors 解析、排程、圖构建、CLI、記憶體管理抽象
- **灰色地帶**：`#ifdef H3_HAVE_CUDA` 包裹的雙軌代碼、std::execution/線程池、mmap/pinned memory 封裝

實作線索（R01 審計已知）：
- `src/engine/`、`src/models/{dit,text,vae}`、`src/kernels/`(CUDA)、`src/quant/`(dispatch 層 quant_dispatch.cpp 已有 CPU/CUDA 分流)
- W4A4 cache（`tela_w4a4` target + `~/.cache/h3/w4a4`）＝既有 CPU 側量化路徑，為抽象層提供現成錨點

產出物：`rd/audit/E-xplatform-split.md`（檔案×分類×依賴 CUDA API 清單）

## X02 Backend 抽象介面

设计要求：
- 介面粒度＝**張量運算層**（matmul/attention/norm/activation/elementwise），不是框架級重寫
- CUDA 路徑必須**直通現有 kernel**（零額外拷貝、零虛表熱路徑開銷可用 CRTP/編譯期分發或函數指標仅在 load 時綁定）
- 驗收：抽象化前後 `h3-bench` 同 case 對拍，wall 退化 ≤3%（超過即退回設計）
- CPU backend 走 oracle 級參考實作（優先正確，速度次之）

## X03 Android ARM64 / NDK / Vulkan Compute 可行性

- 目標裝置：**Samsung Galaxy S24 Ultra**（Snapdragon 8 Gen 3，Adreno 750，Vulkan 1.3，U8/U4 matmul 擴充 `VK_KHR_8bit_storage`/`VK_KHR_16bit_storage`/`VK_KHR_cooperative_matrix` 需上機實查）
- 工具鏈：NDK r26+（clang 17，`-t aarch64-linux-android24`）、` Vulkan SDK for Android`（`libvulkan.so` loader `android.system.lib.vulkan`）
- 記憶體預算：S24U 12GB RAM，可用 ≈8–9GB → DiT 全駐留需 **INT4/W4A4**（NVFP4 checkpoint 11GB 邊界過大，pruned INT8 21GB 不可行，需自建 INT4 量化 + 分層載入）
- 風險清單：Vulkan driver 對 fp16 subnormal 行為、Adreno tile shader 發散、`vkMapMemory` 大區段開銷、Android 進程 32GB VA 限制不適用但 RAM 上限政策需實測

## X04 低記憶體推理路徑（優先序）

INT4 > INT8 > W4A4 > 分層權重載入（層級 streaming：DiT block-wise resident，配合 tela 既有 `max_resident_blocks` 語義）。
tela 既有能力盤點：`--quant dit=int4|w4a8|nvfp4|nvfp4a8`、`tela quantize` 內建 INT4/NVFP4 產量工具、w4a4 cache。
Android 侧：INT4 dequant→fp16 compute（Adreno 無 NVFP4 tensor core 等價物），W4A4 視 cooperative matrix U4 支援度。

## X05 CPU Oracle 與跨平台數值對拍

- 最小算子測試：matmul(dense 量化四格式)/softmax/RMSNorm/GELU/RoPE/attention(小尺寸) 各給 golden 向量
- CPU oracle：純 C++（禁止 SIMD 捷徑可開關），固定 seed latent 進、固定格式出
- 對拍協議：同輸入 → CUDA vs CPU vs(後續)Vulkan 逐算子 max-abs-err + 端到端 latent hash；容差表按格式（int4 路徑給量化誤差預算）
- 落地位置：`native/tests/`（現有 test_*.exe 框架內擴充）

## X06 Android ARM64 交叉編譯流程

CMake toolchain file（NDK）+ `-DTELA_BACKEND=vulkan|cpu`；產出**單一執行檔**（靜態鏈 libc++，vulkan 動態載入）；
CI 化腳本 `scripts/xbuild-android.sh`；實測門檻：在 S24U 上跑 X05 最小算子測試全部 PASS 才算「交叉編譯成功」。

## X07 Vulkan Backend 交接（Hermes-Debian × S24U dsh-go）

交接文檔 `rd/HANDOFF-VULKAN.md`（X07 產出）必須自帶：
- 視窗環境基準（Debian 13 + lavapipe 軟體渲染器做開發期數值對拍，S24U Adreno 做真機效能）
- 已驗收的算子清單＋未驗收清單
- CPU oracle 執行方法與容差表
- 判定順序：Debian lavapipe 數值 PASS → S24U 真機 PASS（跨平台鐵律：目標平台 PASS 只能由該平台實測成立）

## 階段閘門（Android）

- **Android-P1**：單一 DiT block 在 S24U Vulkan 上與 CPU oracle 數值對拍 PASS（real run，附逐層誤差表）
- **Android-P2**：最小影片生成（最小解析度/幀數，音訊可選），真機 wall time + 畫質抽幀檢查

## 與 AI-Phone-Worker 整合

Android 成果（執行檔 + 測試 JSON + 文檔）同步納入 AI-Phone-Worker 專案路徑（待盤點該倉庫位置後補連結）。

## 狀態表

| 輪次 | 狀態 | 證據 |
|---|---|---|
| X01 源碼分離審計 | **完成** | `rd/audit/E-xplatform-split.md`（通用 23/169 檔=13.6%、零 CPU fallback、C API seam 為抽象基底、工作量 1–1.5＋3–6 人月） |
| X02 backend 抽象 | 設計定調（C API seam＋op 綁表，CUDA 直通零拷貝），程式待寫 | 判定閘＝h3-bench 退化 ≤3% |
| X03 Android 可行性 | NOT_VERIFIED（E 已給依賴面初判：cublasLt 可替代、VMM 需等價、fast_math bitwise 高風險） | 待 S24U 上機實查 Vulkan 擴充 |
| X04 低記憶體路盤點 | NOT_VERIFIED | — |
| X05 CPU oracle | 上游已有種子（tests/l0/nvfp4_oracle.h CPU 參照實作），待擴充成跨平台對拍框架。**阻礙實測**：CPU-only configure 直接死於 CUDA 硬綁（`-DCMAKE_CUDA_COMPILER=dummy` → "Configuring incomplete"，LANGUAGES/CUDAToolkit REQUIRED 無開關）→ X05 第一步＝CMake 後端開關最小 patch | — |
| X06 ARM64 交叉編譯 | NOT_VERIFIED | — |
| X07 Vulkan 交接文檔 | NOT_VERIFIED | — |
