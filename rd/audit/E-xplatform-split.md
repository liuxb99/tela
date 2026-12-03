# X01 跨平台移植可行性源碼審計（E：通用 C++ vs CUDA 專屬分離報告）

- 範圍：`native/src` + `native/apps` 全部 C/C++ 檔（commit b193485，只讀審計，未改任何源碼）
- 基數核對：`.cu` 45、`.cuh` 9（裝置碼共 54）；`.cpp/.h` 115；合計 169 檔
- 方法：正則盤點 CUDA API/型號（`cuda*` runtime/driver API、`cublas*`、`__nv_bfloat16`/`__half`/`__global__`、`CUmem*`/`CUdeviceptr`、`CUDA_R_*`/`CUBLAS_*`）+ 本地 include 圖傳遞歸解析 + 抽樣閱讀關鍵檔案

---

## 一、分類統計

| 分類 | 檔數 | 說明與代表檔案 |
|---|---|---|
| **A. CUDA 專屬 — 裝置碼**（`.cu`/`.cuh`） | 54 | 全部 `kernels/**`（attn/conv/embed/flash/linear/norm）、`lora/*.cu`、`plan/{cache,spark}.cu`、`models/dit/{sampler,dwd_head}.cu`、`models/text/{layer,vision}.cu`、`models/vae/**.cu`、`core/heap.cu` |
| **A. CUDA 專屬 — host 側直接寫 CUDA**（.cpp/.h） | 72 | `kernels/gpu/profile.cpp`、`kernels/linear/{blas,linear}.cpp`、15 個 kernels 函式頭（attn.h/linear.h/norm.h/blas.h…）＋ 54 個 engine/models/core 檔：`engine/{engine,codecs,cache,safetensors}.cpp`、`engine/{stages,engine_internal}.h`、`models/dit/*`（block/evaluate/refiner/sampler/weights…）、`core/{arena,check,ring,heap}.cpp/h`、`lora/stack.cpp` 等 |
| **B. 灰色地帶**（檔身零 CUDA，但經自有標頭遞歸拉進 CUDA） | 20 | `apps/h3/main.cpp`、`engine/{options,geometry,pack,banner,c_api}.cpp`、`models/dit/modulation.cpp`、`plan/dense.cpp`、`vae/video/{fit,tile}.cpp`、`gpu/profile.h` 等——本身可編譯，依賴鏈要截斷才談移植 |
| **C. 完全通用 C++**（直達+間接皆零 CUDA） | 23 | `core/{os,parse,math,config,bump,log}.h/cpp`、`layout/layout.cpp/h`、`text/{tokenizer,config}.cpp/h`、`engine/{codecopsd,media}.cpp/h`、`vae/audio/resample.cpp`、`vae/video/config.h`、`apps/h3/serve.h`、`output_name.h` |

關鍵觀察：**「零 CUDA」的只有 23 檔（13.6%）**，且多為工具/解析層；模型與引擎主幹全在 A/B 兩類。另外注意兩個**虛假綠燈**：`apps/h3/{serve,preview}.h` 的 `cuda_stream` 是 `void*` 欄位名（C API 邊界已去 CUDA 型別，見 `include/h3/engine.h:105`），而 `c_api.cpp` 本身乾淨——**C API 是全系統唯一的天然解耦縫**。

---

## 二、關鍵問題

### (a) engine/models 高層邏輯是否與 CUDA kernel 解耦？——「模組化有、抽象層無」

- 目錄即模組：CMake 每目錄一個 static target、依賴單向向下（`native/CMakeLists.txt:75-147`），`engine → model → {gpu,plan,lora} → kernels → core`，無環。函數指標僅 3 處且都不是 backend 分派：stage cache 回調（`engine/cache.h:15-20`）、int4 校準進度（`calibrate_int4.h:20`、`models/dit/model.h:186`）、sampler 目標註冊（`models/dit/sampler.cpp:129`）。
- **呼叫機制是「直調自由函數 + switch 分派 quant 格式」**，不是 vtable/註冊表：
  - `kernels/linear/linear.cpp:20-28` `kind_of(Format,Path)` → `switch` 轉呼叫 `int4/w4a8/nvfp4/int8/bf16::` 各命名空間函數（此即事實上的「quant dispatch」；**repo 裡不存在 `quant_dispatch.cpp`**，`find` 查無此檔）。
  - attention 同型：`attn::attend(Args,Plan,stream)` 單入口、`Path` 選 mma 變體（`attn/attn.h:15-21,73-75`）。
- **但所有介面簽名本身就是 CUDA 型別**：每個 kernel 入口末位都帶 `cudaStream_t`，資料指針全為 `__nv_bfloat16*`/`__half*`（`linear.h:5-7,92-106`、`norm.h:3-4,13-20`、`model.h:16,216-257`、`stages.h:9,21`）。RoPE/attention 組裝/latent 管理/safetensors/VAE 組裝皆如此：連 safetensors 載入器都內嵌裝置路徑（`core/safetensors.h:3-5,55,87` `read_into(__nv_bfloat16*)`、`write_dev(...,cudaStream_t)`）。CLI 主程式 `apps/h3/main.cpp` 檔身乾淨但 include 即拉 CUDA（經 `core/heap.h` 等）。
- 結論：**排程/幾何/pack/請求解析（engine/options/geometry/pack/layout/tokenizer）邏輯上是平台中立的**，可在 ARM 概念上重編；但它們與 CUDA kernel 之間沒有一層「不含 CUDA 型別的介面」，解耦僅到「檔案/目錄」層級，未到「型別」層級。

### (b) 抽 backend 介面要動多少檔案？幾種呼叫模式？

五種呼叫模式（全部要統一成 backend 介面）：
1. `linear::{quantize,multiply,multiply_gate,multiply_swiglu,quantize_norm}`（Format/Path switch）＋各 quant 命名空間直調——分派層 2 檔（`linear.h/cpp`），**host 端呼叫點約 170 處**（grep 計：block.cpp 75、weights.cpp 43、sampler.cpp 30、engine.cpp 27…合計 21 檔 291 處 kernel 家族呼叫）。
2. `norm::/attn::/flash::/embed::/conv::/lora::/dwd_head/sampler/plan` 自由函數 launch，一律傳 `cudaStream_t`。
3. `blas::`（DenseGemm struct → cublasLt）**被非 kernels 檔直接消費**：`models/text/vision.cpp`（自組 `CUBLAS_COMPUTE_32F_FAST_TF32`）、`models/vae/video/decode.cpp`、audio_vae decode/encode 等共 11 檔繞過 linear 層直打 cuBLASLt。
4. **CUDA 型別洩入資料結構**：`stages.h:21`（`std::vector<__nv_bfloat16> Prompt::states`）、`engine/pack.h:1` 區、`model.h` API、`core/{heap,arena}.h`（cudaMalloc/VMM 指標）、`safetensors.h`。
5. 進度/事件回調帶 `cudaStream_t`（`model.h:162-165`、`engine.cpp:710-722`；C 邊界已 `void*` 化，改動止於內部）。

工作量面：**interface 抽取需觸及約 80–90 檔**——54 裝置碼檔（換 backend）＋ ~23 個宣告裝置函數/洩漏型別的標頭＋ 54 個直接寫 CUDA 的 host 檔（換型別/換呼叫），另 20 個灰色檔隨依賴鏈調整。純「bf16/int8 CPU 參考後端」（GEMM、norm、softmax、quant 進出）另估 **2–4 人月**（假設：複用現有線性代數語義、先求功能正確不求 bitwise）；PTX attention 與 Blackwell nvfp4 屬重寫、另計。

### (c) CPU 側是否已有 kernel fallback？——**完全沒有**

- 全 repo 無 `#if` CPU 分支、無 ARM/NEON 巨集、無 host GEMM/attention 參考實作（grep `__aarch64__|_M_ARM|__ARM_NEON` 零命中；「fallback」命中全是參數預設值語義）。
- 事實上的 dispatcher = `linear.cpp`，其五種 Kind 全路由到 CUDA kernel/cuBLASLt；CPU 只做控制流。
- **W4A4 是 CUDA 代碼**，不是 CPU 路徑：`kernels/linear/w4a4_c.cu` 是把 int4/int8 kernel 包成 C ABI 的獨立 SHARED 庫 `tela_w4a4`（靜態 cudart、零 torch，供 ComfyUI-Tela 外掛；`CMakeLists.txt:59,169-195`），引擎本體則經 `weights_w4a4.cpp`/`decode_w4a4.cu` 靜態連結同一批 kernel。
- 現有 CPU 計算僅非核心運算：resample（`vae/audio/resample.cpp`）、tokenizer、FFmpeg 解碼（codecopsd）、pack/geometry。

### (d) CMake 對 CPU-only 編譯的阻礙點

1. `project(h3 LANGUAGES CXX CUDA)`（L16）與 `find_package(CUDAToolkit REQUIRED)`（L40）——CUDA 語言無條件啟用。
2. 每個 `h3_library()` glob 都含 `*.cu`（L75-107,142），無 per-target CUDA 開關；`_120a` object-lib + `H3_HAVE_SM120_ARCH=1`（L46-73）與 `--use_fast_math`（L89-91）綁 CUDA 語意。
3. 無條件連結：`CUDA::cudart`（L78）、`CUDA::cublasLt`（L84, L184）、`CUDA::nvml`（L215 選裝）。
4. `tela_w4a4` 純 CUDA SHARED 目標（L170-195）、tests glob `tests/*/*.cu`（L257）。
5. `CMAKE_CUDA_ARCHITECTURES 86 89 120` 預設（L25-27）與 host-compiler/nvcc 探測寫死 x86/Linux 路徑（L3-14）。
6. 選裝項非 CUDA 但需 ARM 重建：patched static FFmpeg 5.1（`H3_HAVE_CODEC_GAZER`，L118-133）。
7. 正面因素：MSVC/UNIX 雙分支已有（L30-38、L163-167、L240-250），`-fPIC`/version-script/rpath 均標準做法；ARM 上只要把 CUDA 語言與 CUDAToolkit 改成 `option(H3_BACKEND_CUDA ON)` 條件化，並讓各 target 的 `.cu` glob 與 cublasLt 連結隨開關消失即可，結構性障礙集中且可修。

### (e) 第三方依賴與可替代性

| 依賴 | 用處 | 位置 | 可替代性 |
|---|---|---|---|
| `CUDA::cublasLt` | bf16/int8 dense GEMM、TF32 | `blas.cpp/h`（39 呼）、`vision.cpp`、audio/vae 直用 11 檔 | 高（cuBLASLt 類介面 → oneDNN/MKL/OpenBLAS/CPU kernel） |
| CUTLASS（headers） | INT8 GEMM、`nvfp4_gemm_120a`（Blackwell 專屬） | `CMakeLists.txt:69,85`、`kernels/linear/*_120a.cu` | 中（數學可移植，指令級要重寫） |
| `CUDA::cudart`（heap.cu 另用 driver VMM `CUmem*`） | 記憶體 park/keep、VRAM 預算 | `core/heap.cu`、`gpu/profile.cpp` | 需 backend 等價機制（高风险，見下） |
| nlohmann/json | safetensors 元資料、tokenizer 詞表 | `CMakeLists.txt:77,104,144` | 易 |
| patched static FFmpeg 5.1 | CodecOPSD token 剪枝 | `engine/codecopsd.cpp`（`H3_HAVE_CODEC_GAZER` 開關） | 中（ARM 重 build patch） |
| `CUDA::nvml` / nvtx | bench 覆蓋、profiler 註記（`perf.h:58` `H3_HAS_NVTX`） | 選裝 | 可砍 |
| cuDNN | **無使用**（grep 零命中） | — | — |
| inline PTX/`mma` | attention mma_int8/fp8、spark 位元相容 | `attn/common/ptx.cuh`、`rows.cuh`、`spark/layout.cuh` | 低（重寫） |

---

## 三、移植工作量粗估（假設：先 CPU/ARM64 功能版，bitwise 相容次之）

1. CMake 後端開關化：~1 人日（阻礙點集中於單檔）。
2. 型別去汙（`cudaStream_t`→`Backend::Stream` 不透明型、`__nv_bfloat16`→自訂 bf16/float 容器）：~80 檔機械改写＋介面重審，2–4 人週。
3. linear/norm backend 介面抽取（呼叫模式 1–3 收斂為單一介面）：~2 人週設計＋逐檔遷移。
4. CPU 參考後端（bf16 GEMM、norm/modulate/gate、softmax attention、quant/dequant 五形式進出）：**2–4 人月**。
5. 記憶體/排程層後端化（heap VMM、arena、profile、engine device 切換）：1–2 人月（CPU 上多半直接簡化，但程式碼要重寫）。
6. attention（PTX mma）與 nvfp4（Blackwell 120a）CPU 版：重寫，另估。
總量級：**結構改造 1–1.5 人月＋後端實作 3–6 人月**可達「CPU 可跑通 bf16/int8 端到端」；w4a8/nvfp4/Spark bitwise 路徑另計。

## 四、最大風險三條

1. **CUDA 型別穿層汙染**：`cudaStream_t`/`__nv_bfloat16` 直接出現在 72 個 host 檔與 engine 公共結構（`stages.h:21`、`safetensors.h:55,87`、`model.h:216-257`），解耦是「全系統型別替換」而非「kernels/ 抽換」；任何遗漏點都會讓 ARM 編譯直接失敗。
2. **計算核心 100% 裝置化、零 fallback**：五種 quant 全部路由 CUDA kernel/cuBLASLt/CUTLASS，attention 全為手寫 PTX mma（含 Blackwell-only `_120a`）；CPU 端要新寫全部數值核心，而 Spark 路徑的位元相容已被 `--use_fast_math` 語意綁死（`CMakeLists.txt:87-91` 註解自證），跨平台逐位對齊幾乎不可能，品質回歸基線要先定義。
3. **runtime 狀態機內嵌 NVIDIA 裝置事實**：VRAM 預算（`cudaMemGetInfo`，`engine.cpp:42`）、驅動 VMM park/keep（`heap.cu`/`heap.h:27-29`）、device 切換重建 stream（`engine.cpp:386-393`）、profile 依 `cudaDeviceProp` 選精確度路徑——顯現管理與排程語意綁在 CUDA driver；ARM/NPU backend 若無等價機制，得先把 residency/預算模型抽象化，否則 engine 主循環（`engine.cpp:700-760`）無法照搬。

## 五、附註（與委託前提的差异）

- 委託書所述 `quant_dispatch.cpp`（CPU/CUDA 分流）**在本 repo 不存在**；等價物 `kernels/linear/linear.cpp` 只做格式 switch、無 CPU 路徑。
- `H3_HAVE_SM120_ARCH` 條件編譯僅一處消費：`kernels/linear/nvfp4_quant.cu:813`；SM120 閘門主要靠檔名約定（`*_120a.cu`）與 CMake glob（L44-73），`gpu/profile.cpp:24` 做執行期 cc 檢查。
- 本次審計未修改任何源碼；唯一新增檔即本報告。
