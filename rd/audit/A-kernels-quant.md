# tela R01 稽核 — Area A：CUDA Kernels 與量化精度路徑

- 倉庫：`D:/AI-Design/tela-native`（tela upstream clone），commit `b193485926da2315feffa45b3698ea5909d54d0e`
- 稽核日期：2026-12-03（静态閱讀稽核，未編譯、未執行 GPU）
- 範圍：`native/src/kernels`、`native/src/gpu`、`native/include`、`native/third_party/cutlass` 使用、`native/CMakeLists.txt`、`CMakePresets.json`、精度選擇邏輯（`src/engine/options.cpp`、`src/gpu/profile.cpp`、`src/models/dit/weights*.cpp`）
- 標記規則：所有 file:line 均經 grep/sed 直接核對；無法從原始碼確認的宣稱標記 **NOT_VERIFIED**
- 目標硬體脈絡：RTX 5060 Ti（sm_120 Blackwell、16GB）、Windows native MSVC、CUDA 13.3

---

## 1. NVFP4 / NVFP4A8 sm_120 warp-level FP4 Tensor Core kernel

實作位置：`native/src/kernels/linear/nvfp4_gemm_120a.cu`（檔名後綴 `_120a` 本身即 CMake 編譯閘門鍵，見 §5）。

### 1.1 實作方式：手寫 warp-level kernel + CUTLASS CuTe「原子」，非 CUTLASS 管線
- 只引入 CuTe 架構標頭：`nvfp4_gemm_120a.cu:7-9`（`cute/config.hpp`、`cute/arch/mma_sm120.hpp`、`cute/arch/mma_sm80.hpp`）。整個 kernel 的 pipeline、shared memory 佈局、producer/consumer、epilogue 全是手寫，不使用 CUTLASS `GemmUniversal`/ Collective 管線。
- vendored CUTLASS 為 **v4.6.0 headers-only**（`native/third_party/cutlass/UPSTREAM:1`「Version: v4.6.0」；CMake 以 INTERFACE 匯入 `cutlass/include`，`CMakeLists.txt:79-82`）。
- FP4 MMA 直接叫 CuTe SM120 BLOCKSCALED 原子：`nvfp4_gemm_120a.cu:86-97`
  `SM120::BLOCKSCALED::SM120_16x8x64_TN_VS<e2m1, e2m1, float, UE4M3(scale), 16/*SF_VEC*/>`，封在 `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200`，否則 `__trap()`（:98-99）。
- MXFP8 MMA（A8 路徑用）：`nvfp4_gemm_120a.cu:102-117`
  `SM120::BLOCKSCALED::SM120_16x8x32_TN_VS<e4m3, e4m3, float, UE8M0(scale), 32>`，同樣 `>=1200` 守衛，否則 `__trap()`（:116）。
- 換句話說：PTX 指令本身藏在 CuTe 原子內（block-scaled `mma.sync...kind::mxf4nvf4 / mxf8f6f4`），kernel 端不直接寫 asm；kernel 內唯二的手寫 PTX 解碼是 `cvt.rn.f16x2.e2m1x2`（:137）與 `cvt.rn.satfinite.e4m3x2.f16x2`（:143）。

### 1.2 兩個 kernel 與 tile/pipeline 參數
- `nvfp4_gemm_kernel`（NVFP4，W4A4 scale-blocked）：`nvfp4_gemm_120a.cu:288-289`，`__launch_bounds__(k_threads=256, 1)`。
- `nvfp4a8_gemm_kernel`（NVFP4A8：FP4 權重 × MXFP8 啟用）：`nvfp4_gemm_120a.cu:480-481`，`__launch_bounds__(256, 1)`。
- Tile：BM=128、BN=256、BK=128、`k_stages=3`（3 段 cp.async 流水線，雙緩衝 prefetch：`issue_tile(kt+2,...)`，:294-400）、執行緒 256（8 warp，warp-level MMA）：:18-23。
- Shared memory：`SmemMain` 82,944B、`SmemA8Main` 59,136B，`static_assert ≤ 101,376`（sm_120 的 opt-in 上限，:25-56）；host 端以 `MaxCarveout=true` 的 `cudaFuncSetAttribute(..., MaxDynamicSharedMemorySize)` 啟用（:693/:702），`configure_smem` 快取結果（:678-695）。
- dual_swiglu 變體把 BN 拆成 2×128 半欄（:294/:300），reuse `w4a8::detail::map_cta` 做 L2 分塊重排（:304）。
- host 進入點 `launch_gemm_120a(...)`（:716），由 `nvfp4::detail::dispatch_gemm` 呼叫（`nvfp4_quant.cu:810-814`）。

### 1.3 A8（MXFP8 啟用）路徑的内部轉換
- 啟用端存 **MXFP8**：e4m3、32 元素 block、UE8M0（純 2 的冪）scale——量化 kernel：`nvfp4_quant.cu` `quantize_block32_mxfp8`（:107）、打包 `store_packed_sf2_u16`（:122）、kernel :366-421。
- 權重端維持 FP4 packed，GEMM 迴圈內以**硬體 cvt**把 e2m1 轉 e4m3（`e2m1x8_to_e4m3x8`，`nvfp4_gemm_120a.cu:119-147`），高階 scale 用 UE8M0 重組（:166-167）；B 矩阵在 smem 中先轉成 e4m3 再做 16×8×32 block-scaled MMA（`SmemA8Main`，:32-37）。
- 這是把 FP4 權重「升格」成 FP8 給 MMA 用（省權重記憶體、吃 FP8 tensor core 吞吐），不是靜默降精度。

### 1.4 FP4/FP8 數值編解碼
- `nvfp4_format.h`：`decode_e2m1`（:53）、`encode_e2m1`（:63，純軟體 8-bin 閾值表）、`encode_ue4m3`（:96）、`encode_ue8m0_ceil`（:129，ceil-to-power-of-2）。GPU 端另有 PTX cvt 版本：`nvfp4_quant.cu:90-92`（`cvt.rn.satfinite.e4m3x2.f16x2`，守衛 `__CUDA_ARCH__>=890`）。
- 權重量化：`nvfp4_quant.cu:936 quantize_weight()`（amax → finalize scale → pack kernel，含 `search_4over6` 的 4-over-6 scale 搜尋變體）；校準（smooth）：`:959 calibrate_weight()`（weight 欄 RMS × 啟用 RMS 逆幾何平均、誤差雙重最小化、可選 Hadamard-16 前置旋轉）。
- 校準結果寫入 checkpoint 的 `calibrate_cache`（`weights_nvfp4.cpp:218-`，命中快取時 log「nvfp4 calibrate cache hit (key=...)」:283；未命中走 `calibrate_and_write` :115-126）。

### 1.5 暫存器溢位（spill）宣稱
- 宣稱位階：`README.md:54`（NVFP4 線性 1,265.5 TOPS、**0 spills**，於 `RTX PRO 6000 Blackwell Workstation Edition`＝sm_120、CUDA 12.9 量測）、`README.md:38` 與 `README.md:321`（全專案 zero-spill 宣稱）、`docs/calibration.md:13-14`（RTX 4090：W4A8 408–424 TOPS、W4A4 1003.8 TOPS，0 spills）。
- 程式內可查證的 spill 對策僅見於 W4A4 kernel：`docs/architecture/tricks.md:110`（`asm volatile("" : "+r"(acc[0][0][0]))` 零指令屏障防 ptxas 對 acc 的 hoist/sink，避免 2400B 溢位；引 `src/kernels/linear/int4_gemm.cu`），`CODING_STYLE.md:257` 重複此規則；attention 端 `dense.cu:504` 註解（12-warp CTA 壓在 168 regs→3 CTA/SM，PvFp8 靠 8×3/4×3 累加器達成）。
- NVFP4 kernel 的 0-spill **無檔內 ptxas 證據**（build 未開 `--ptxas-options=-v`）→ **NOT_VERIFIED**（僅 README 宣稱）。

---

## 2. W4A8 GEMM、INT8 GEMM、MXFP8（dit=nvfp4a8）路徑

### 2.1 W4A8（int4 權重 × int8 啟用）
- 手寫 kernel：`src/kernels/linear/w4a8_gemm.cu:107` `gemm_kernel`，`__launch_bounds__(kThreads, 1)`；FP8 版共用模板旗標（`quant_int4_kernel<IsW4A8>` 等）。
- MMA 用 s8×s8：`int4_common.cuh:239-257`（`mma.sync...s32.s8.s8.s32`，u8 啟用 × s8 權重、int32 累加）→ 全 arch 可用（s8 在 sm_90+ 仍支援）。
- Group scale：GroupSize 64/128（`int4_gemm.cu:48` `static_assert(GroupSize==64||128)`）＋ smooth（activation RMS 平滑）＋ 可選 Hadamard；epilogue 的 LoRA 分支用 bf16 MMA（`int4_common.cuh:228-232`）。
- 啟用量化 kernel `quant_int4_kernel`（`w4a8_gemm.cu:48-`，同檔另供 W4A4 int4 啟用版 `quant_int4_gemm.cu`）。
- 宣稱 408–424 TOPS 於 4090、0 spills（`docs/calibration.md:13`、`README.md:38`）→ 效能數字 NOT_VERIFIED（本稽核未跑）。

### 2.2 W4A4（int4 權重 × int4 啟用，即 `--quant dit=int4` 的 base 路徑）
- `src/kernels/linear/int4_gemm.cu:41-48` `gemm_int4_kernel`，`__launch_bounds__(kThreads, 2)`；smem 99,840B（`docs/architecture/tricks.md:110`，上限 101,376）。
- MMA 用 **s4×s4**：`int4_common.cuh:207-223`（`mma.sync...s32.s4.s4.s32`）。**注意：該 asm 沒有 `__CUDA_ARCH__` 守衛**（全 src 的守衛僅 6 處且都在 attn/quant，見 §3.3）；s4x4 在 cc≥90 硬體已移除（程式註解 `profile.cpp:28-29`、錯誤訊息 `options.cpp:189-190`），因此 sm_120 建置下此 asm 仍需 ptxas 接受、執行則由 dispatch 擋掉（`profile.cpp:86`）。ptxas 對 sm_120 接受 s4 asm 的事實由「CI 以 86;89;120 建置成功」間接支持，未實測 → **NOT_VERIFIED**。宣稱 1003.8 TOPS 僅限 4090（`docs/calibration.md:14`），Blackwell 上 W4A4 效能未知。
- 校準：`int4_gemm.cu:676 calibrate_weight()`（group-128 + smooth，含可選 Hadamard；`calibrate_int4` `w4a8_gemm.cu` 尾段同理）。

### 2.3 INT8 GEMM（weights=int8，text encoder 等）
- CUTLASS 2.x 式 CollectiveMma：`int8.cu:378-398`（plain）與 `:419-426`（gate），tile `Shape<_128,_256,_64>`、Warp `<_64,_64,_64>`、Instruction `<_16,_8,_32>`（s8）、`DispatchPolicy cutlass::arch::Sm80`、`OpMultiplyAddSaturate`。
- _epilogue 用 CUTLASS EVT：`Sm80EVT`+`Sm80NoSmemWarpSpecialized`（1×1 cluster）（`int8.cu:390-394`、`:413-417`）——`Sm80*` 型別標籤只是 dispatch tag，編譯目標涵蓋 86/89/120，無 arch 守衛。
- swiglu 走獨立手寫 `dual_swiglu_kernel`（`int8.cu:500-517`），host `multiply_swiglu` :643。
- host 端 heuristic：L2<32MB 且 rows≥8192 時用 Swizzle<4> 版 multiply（`int8.cu:616-617`）。5060 Ti L2 為 32MB 級別 → 走 `<8>` 分支（device_l2_bytes 於執行期讀取，正確性與 arch 無關）。
- 另有 cuBLASLt 連結（`CMakeLists.txt:84` `CUDA::cublasLt`）供 bf16 dense/fused GEMM 用，**不是** INT8 路徑。

### 2.4 MXFP8 啟用路徑（dit=nvfp4a8 的完整鏈）
- `options.cpp:166`：`dit=nvfp4a8` → `weights=nvfp4 + linear=w4a8`（activation 以 MXFP8 量化、線性 GEMM 走 `launch_gemm_120a` 的 A8 kernel）。
- 啟用量化：`nvfp4_quant.cu` 的 MXFP8 kernels（:366-421）；`quantize(Format::nvfp4, Path::w4a8, ...)` 分派（`nvfp4_quant.cu:872-876`：base→FP4 啟用 kernel，w4a8→MXFP8 啟用 kernel）。
- 對照測試：`tests/l0/kernels_linear_nvfp4.cpp` 以 CPU oracle（`tests/l0/nvfp4_oracle.h` `quantize_host`/`gemm_a8_reference_host`）逐輸出比對 NVFP4 與 NVFP4A8（非黑盒），無 CUDA 或非 120/121 GPU 時明確 SKIP（:676-681）。

---

## 3. 精度選擇邏輯與「靜默降級」調查

### 3.1 GPU facts（`src/gpu/profile.cpp`）
- `facts.has_fp8 = cc >= 89`（:51）、`facts.has_fp4 = (cc==120 || cc==121)`（:52）——**has_fp4 是硬編碼 120/121**，sm_100/103（資料中心 Blackwell）即使硬體有 block-scaled MMA 也算「無 FP4」。
- `pick(facts, overrides)`（:58-77）：預設 `weights=int8`；若使用者給 int4 → `linear=w4a8`、weights=int4（:62-65）；`sparse`/`dense` 在 `has_fp8` 時預設 `mma_fp8`，否則 `mma_int8`（:71-75）；`tested = (cc==86||89) || has_fp4`（:59-60）——不在測試矩陣的 arch（如 sm_100）會印 untested banner（`engine.cpp:375-377`），但仍繼續跑。
- `supported(format, path, facts)`（:79-87）：`nvfp4 ⇒ has_fp4`（:80，**cc 非 120/121 時選 nvfp4 直接 throw**）；`int4 + base ⇒ !(cc>=90)`（:86，錯誤訊息見 :82-85，指 s4x4 吞吐在 cc≥90 被移除）。

### 3.2 使用者旗標→內部精度（`src/engine/options.cpp`）
- `apply_quant`（:154-192）：`dit=nvfp4` → weights=nvfp4、linear=base、dense/sparse=fp8（:164-165）；`dit=nvfp4a8` → weights=nvfp4、linear=w4a8（:166）；`vae-enc=nvfp4` → vae_dec=fp8（:162-163）；`vae-enc=int8` → vae_dec=int8（:163）；`text=int4` 僅設 `is_text_int4` 旗標（:184）。唯一明確的 CLI arch 錯誤：`vae-dec=int4` 一律拒（:180-181）。
- `pick_profile`（:508-528）：自足 NVFP4 checkpoint（檔內 dtype u8 + f8_e4m3/f32 scales，偵測 `weights_nvfp4.cpp:200 is_self_contained_nvfp4`、probe `:24-31`）會**自動覆蓋** `weights=nvfp4, linear=base`（:518-527）——即使沒給 `--quant`。注意自動選的是 **base（NVFP4）** 而非 nvfp4a8。
- 載入端閘門（`src/models/dit/weights.cpp`）：自足 NVFP4 ckpt 必須配 `dit=nvfp4|nvfp4a8`，否則明確 throw（:595-602，附「NVFP4 需要 sm_120/sm_121」與 `--quant dit=nvfp4a8` 建議）；bf16 ckpt 要求 nvfp4 profile 卻遇 NVFP4 權重檔 → 也 throw（:604-610）。resident 載入 `:738-753`（自足→`load_self_contained`，calibrated→`calibrate_and_write`，見 `weights_nvfp4.cpp:294-304`）；streaming 同軌（:807-822）。
- 執行期標籤：`engine.cpp:399-402` 依 profile 印 `W4A4/W4A8/NVFP4/NVFP4A8`；視窗不足時建議 `w4a8`（:633-638，對 16GB 單檔 1-pass 的建議）。
- quantize 子命令僅接受 `int4|nvfp4`（`options.cpp:285-288`），`nvfp4-hadamard` 旗標（:290-295）。

### 3.3 kernel 層硬守衛（compile-time / runtime）
- **編譯期**：`CMakeLists.txt:44-72`——凡檔名符合 `^(nvfp4|w4a8|sparse)[^_]*_120a\.cu$`（現行命中檔：`nvfp4_gemm_120a.cu`、`nvfp4_quant.cu`）只在 arch 列表含 `120/120a/120f/121/121a/121f` 時編入獨立 OBJECT library，並設 `CUDA_ARCHITECTURES=<120a|120f>` 與 `-DH3_HAVE_SM120_ARCH=1`（:65-71）；arch 列表不含 120 系時**整個檔案被剔除**（:62-63）且巨集未定義。
- **執行期（兩層）**：
  1. `nvfp4::detail::dispatch_gemm`（`nvfp4_quant.cu:810-820`）先呼叫 `check_sm120_device()`（:736-：`cc!=120 && cc!=121` → throw「requires an NVIDIA Blackwell consumer GPU (sm_120 or sm_121)」），再 `#if defined(H3_HAVE_SM120_ARCH)` 才 `launch_gemm_120a`，`#else` throw「built without sm_120/sm_121」——**無 cublas/其他 kernel 的隱性退路**。
  2. 上層 `gpu::pick`/`supported`（§3.1）在 profile 決定階段就 throw。
- **kernel 內守衛**（僅 6 處 `__CUDA_ARCH__`，grep 全 src）：`attn/common/ptx.cuh:96`（`__trap()`，e4m3 MMA 守衛 >=890）、`attn/common/layout.cuh:110`、`attn/chunked.cu:168/194`、`attn/spark/summarize.cu:14`、`linear/nvfp4_gemm_120a.cu:98/116/148`、`linear/nvfp4_quant.cu:92`。全部 fail-fast（throw 或 `__trap()`），無靜默換算法。**但 linear 的 W4A4 s4 asm 與 int8.cu 的 CUTLASS Sm80 型別無守衛（見 §2.2/§2.3）**。

### 3.4 靜默降級判定（重點結論）
- **NVFP4/W4A8 沒有「靜默變另一精度」的代碼路徑**：所有 mismatch（選 nvfp4 但無硬體、無 120 建置、ckpt 與旗標不合）皆為顯式 `runtime_error`。
- 三個「安靜點」（非降精度、但可能出乎使用者預期）：
  1. `text=int4` 無 arch 檢查（`options.cpp:184`）；其在 cc≥90 的實際承載 kernel/精度路徑未經獨立驗證 → **NOT_VERIFIED**（若走 s4 路徑會 Illegal instruction 而非靜默，若內部改以 int8 承載才算靜默——未在 options/weights 中找到 text 層 int4→int8 的轉換程式碼）。
  2. 自足 NVFP4 ckpt 自動走 **NVFP4(base)** 而非使用者可能期待的 NVFP4A8（`options.cpp:521-523`）。
  3. 建置不含 120 時，錯誤在**第一次 NVFP4 linear 執行時**才拋（load 之後），不是 configure 期——晚爆但不靜默。
- sm_100/sm_103：NVFP4 checkpoint 直接 throw（`profile.cpp:52`+`:80`）；不會靜默 fallback 到 W4A8/FP8——需手動改 `--quant dit=int4` 等。

---

## 4. Attention kernels：SageAttention FP8/INT8、FlashAttention-2、SpargeAttn PV-Skip

### 4.1 dense（Sage 風格 dense attention）
- `src/kernels/attn/dense.cu`：三種 PV 累加器 `PvF16`（:25-26，pv_tau=-11.0）/ `PvFp8`（:54-81，e4m3 P×V，shift=8、pv_tau=-11.0）/ `PvInt8`（:87-90，pv_tau=-12.5）＋ `PvSol8`（以 `PvFp8::v_dst` 承載，:91）。分派：dense kernel `:507-511`、PV `:542-544`（`mma_fp8→PvFp8`、`mma_int8(_f16)→PvInt8/PvF16`）。
- FP8 基礎設施在 `attn/common/ptx.cuh`：`mma_e4m3_f16`（:83-95，`#if __CUDA_ARCH__>=890` 否則 `__trap()` :96——因此 FP8 attention 在 sm_86 上不可執行、89/120 可）、`device_has_fp8()` = cc≥89（:174-193）。
- **arch 覆蓋**：dense.cu 全檔無 arch 排除；FP8 attention 對 sm_120 全開（cc≥89 條件滿足）。注意 e4m3 MMA 是 `mma.sync` warp-level 版（非 tcgen05）——README 的 Sage 實測數字是 Ada/Ampere 卡（RTX 4090/3090 級，`README.md:22-37`），Blackwell 上的 dense attention 效能 **無實測 → NOT_VERIFIED**。

### 4.2 SpargeAttn 風格（chunked/spark PV-Skip）
- PV-Skip 以 logit 閾值跳過 PV tile：`dense.cu:236-252` `track_max_or_skip(... pv_tau ...)`（warp ballot `__any_sync` 判斷整 tile 是否可能被 P 救回）；chunked 版 `chunked.cu:243-260` 同型。
- spark 路由 = SpargeAttn 式路由：INT8 centroid×pool-K 打分（`attn/spark/route.cu:16-`「mirrors SpargeAttn's routing GEMM」）、summarize（`spark/summarize.cu`；檔首 `#if __CUDA_ARCH__>=890` 守衛 :14，無 890 時 `__trap()` :105——e2m1/FP8 摘要路徑），exact 兜底（`spark/exact.cu`，launch_bounds(128,3)）、overlap 快取（`spark/overlap.cu`）。
- 執行期 arch 聯防：`chunked.cu:1032` `.is_fp8_v = (path==Path::mma_fp8) && ptx::device_has_fp8()`——即使使用者硬選 mma_fp8，非 89+ 設備自動退回 int8/fp16 版 kernel（這是一處**受控的執行期降路徑**，且 `options.cpp` 的 supported 檢查會先擋 `path=fp8` on cc<89；fp8 path 對 cc 86 明確 throw——`profile.cpp` 未擋 path=fp8？`options.cpp:170-175` 有 `is_fp8_path(path)` 檢查搭配 supported → 86 上 dense=fp8 會 throw）。
- Blackwell 特例：`dense.cu:396-397`/`chunked.cu:325-326` 註解——sm_120 的 cp.async 對 16B 區域 vector 靜默退化為 2×8B，因此 `async_copy_unit` 對 `bytes_per_lane==16` 直接改走 LDG 路徑（正确性适配，非性能降級）。

### 4.3 FlashAttention-2
- `src/kernels/flash/flash.cu`：**BF16-only** FA-2 移植（QK bf16→f32 `:219-237`；PV 對稱 bf16 `:273-290`；head_dim 64/128 dispatch `:634-639`；smem 依 `SM_count*48KB` 反推 CTA `:583-602`，sm_120 每 SM 100KB 可用時取 85KB/42.5KB 分支——`smem_per_sm` 依 `__CUDA_ARCH__` 1200/1210→100KB、900→228KB、860→100KB，:571-581）。無 arch 排除、無 FP8 版。
- 實際用戶僅 text encoder（`models/text/layer.cpp`）、CLIP vision（`models/vision.cpp:574-578`）、video VAE decode（`models/vae/video/decode.cpp:460-464`）；**DiT self-attn 不用 flash**，走 dense/chunked。

---

## 5. Build gating（CMakeLists.txt + CMakePresets.json + CI）

- **CMake ≥ 3.28**（`CMakeLists.txt:1`）；C++20 + `CMAKE_CUDA_STANDARD 20`（:20）。
- **預設 arch 列表：`86 89 120`**（:25-26，可用 `-DCMAKE_CUDA_ARCHITECTURES` 覆蓋）→ 預設建置即含 sm_120，5060 Ti 直接可用 NVFP4。
- **MSVC 原生支援**：`MSVC` 分支加 `/utf-8 /bigobj /permissive- /FS /wd4828 /Zc:preprocessor`、定義 `WIN32_LEAN_AND_MEAN NOMINMAX`（:30-35）；README 給 `--preset dev`（Debug+Ninja，`CMakePresets.json:10-19`）。無 Visual Studio generator 專屬 preset，但 Ninja/VS 皆由 CMake 標準路徑可行（未實測 VS generator → NOT_VERIFIED）。
- **`find_package(CUDAToolkit REQUIRED)` 無版本下限**（:40）；arch 120 需 nvcc ≥12.8（CUDA 12.8 引入 sm_120；預設列表含 120 時舊 nvcc 会在編譯階段硬失敗，無友善檢查）。`120f` 變體需 nvcc≥12.9 且 CMake≥3.31，否則退 `120a`（:52-56）——退階是**編譯目標收斂**，非精度降級。
- **_120a 專檔機制**（:44-72）：見 §3.3。quirk：`OBJECT` 庫的 `CUDA_ARCHITECTURES` 固定寫 `h3_120_arch`（120a/120f）（:67），即使 preset 傳的是 **121**——sm121 建置下 NVFP4 kernel 產 120a SASS，依賴同 major（12）SASS 相容在 GB10 載入 → 假設未驗證 **NOT_VERIFIED**。
- **presets**：`dev`、`sm86`、`sm89`、`sm120`（RTX 5090；displayName 自註「built, expected to work, untested (no hardware)」，:40-44）、`sm121`（DGX Spark，「requires CUDA 12.8+」，:45-53）。即 **sm_120 建置有驗證、實測無**；README 的 Blackwell 數字來自租用的 RTX PRO 6000 Blackwell（sm_120，`README.md:54`）。
- **CI**：`release.yml` Linux＋Windows-2022 fatbin（:22-23），Windows 裝 **CUDA 12.8.1**（:47-53），Configure 註記「fatbin sm_86;sm_89;sm_120」`-DCMAKE_CUDA_ARCHITECTURES="86;89;120"`（:69/:87）→ CI 的 nvcc 12.8.1 < 12.9，依 :52-56 走 **120a**；發佈 wheel 為 fatbin 86/89/120。`perf-lint.yml` 純 lint、無 CUDA（grep 無命中）。
- 其他：`h3_engine` 鏈 `h3_kernels`＋`CUDA::cublas/cublasLt/cudart`（:75-84）；`spark/exact.cu` 與 `attn/common/ptx.cuh` 以 `--use_fast_math` 單獨編譯（:89-91）；CUTLASS headers-only INTERFACE（:79-82）；Windows 需 Vulkan SDK（loader 用 vkGetInstanceProcAddr，:15-17、:128）。

---

## 6. NOT_VERIFIED 清單（本稽核無法证实者）

1. NVFP4 kernel「0 spills」宣稱（README.md:54/321）——無 build 內 ptxas -v 產物。
2. 所有 TOPS 數字（1265.5 / 1003.8 / 408-424 等）——未執行 benchmark。
3. sm_120 上 ptxas 是否接受無守衛的 `mma.sync...s4.s4` asm（int4_common.cuh:212/223）——僅由 CI 86;89;120 建置成功間接推定。
4. sm121 preset 下 120a cubin 在 GB10（sm_121）的載入相容性。
5. `text=int4` 在 cc≥90 的實際執行精度路徑（int8 承載抑或 s4 直跑）。
6. Blackwell 上 dense/chunked FP8 attention 的實測效能（README 僅 Ada/Ampere 數字）。
7. Visual Studio generator 建置可行性（僅 presets 用 Ninja）。
8. sm_100/sm_103 裝置行為僅讀碼推論（無硬體）。

---

## 7. 小結（給 5060 Ti 16GB 使用者）

- 預設建置（86 89 120）在 5060 Ti 上 **NVFP4 / NVFP4A8 原生可用**（nvcc≥12.8 即可；CUDA 13.3 遠超過，且 CMake≥3.31 時自動用 120f 前向相容變體）。
- 精度選擇全部顯式化：profile 決定階段、載入階段、kernel dispatch 階段三道閘門皆 throw，未發現靜默精度 fallback；唯一執行期自動換路徑是 spark `is_fp8_v` 聯防（cc<89 自動 int8，5060 Ti 不觸發）。
- 主要風險集中在「未驗證」而非「靜默」：sm_120 無自有硬體實測、0-spill 與 TOPS 為宣稱、120a/121 相容假設、W4A4（int4 base）在 Blackwell 硬體上已被 dispatch 排除（`profile.cpp:86`），Blackwell 上 DiT 可用的低精度選項只有 NVFP4/NVFP4A8/W4A8 三條。
