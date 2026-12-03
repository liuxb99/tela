# X02 Backend 抽象介面設計（定稿草案 v1）

> 前提（X01 實證）：通用 C++ 僅 13.6%；簽名級 CUDA 型別汙染 72 檔；計算核心 100% 裝置化；
> 唯一天然解耦縫 = C API（`include/h3/engine.h`，stream 以 `void*` 過界）。
> 硬約束（使用者）：**不可因抽象化造成明顯速度退化** → 判定閘：抽象化前後 `h3-bench` 同 case
> wall 退化 ≤3%，超過即退回設計。CUDA 路徑必須直通現有 kernel，零額外拷貝。

## 設計原則

1. **厚 seam、薄介面**：不在每個 op 上加虛表。抽象只存在于 **engine↔compute 邊界**（既有 C API 層），
   engine/models 高層代碼改吃 backend handle，不碰 op 級虛函數。
2. **綁定一次、熱路徑零間接**：每個 backend 在 init 時產出一張 **靜態 op 表**（POD struct of function
   pointers，綁定後存進 engine ctx）。熱路徑呼叫＝單層 `(*tbl.op)(...)`，與今日 `linear.cpp` switch
   同一級開銷（現況已是运行时分派，不退步）。
3. **型號隔離**：`hStream`（void*）、`hF16`（uint16_t storage）等 opaque 型別只在邊界使用；
   CUDA backend 內部 cast 回 cudaStream_t/__nv_bfloat16，零拷貝。CPU/Vulkan backend 各自實作同 ABI。
4. **分層載入語意移植**：driver-VMM 依賴（resident/park/keep）抽成 `hHeap` 抽象
   （alloc/resident_window/park/restore）；CUDA 走現有 VMM，CPU 走 mmap+pinned 分頁，Vulkan 走
   host-staged 環（對應 ring 語意）。
5. **數值契約**：`--use_fast_math` 的 CUDA bitwise 特性寫進對拍容差表（CPU oracle 不追 bitwise，
   追格式化誤差預算）——X05 容差表是 X02 ABI 的一部分。

## Op 表 v1（最小完备集，按 DiT block 執行閉包）

對拍/移植第一目標 = **單一 DiT block 正確執行**（Android-P1），故 op 表先覆蓋 block 閉包：

| 群 | op | 現況對應 | 後端實作優先 |
|---|---|---|---|
| linear | `gemm_wXaY`(format tag: int8/w4a8/int4/nvfp4/nvfp4a8/bf16) | `linear.cpp kind_of` switch | CUDA 直通；CPU=参考實作 |
| attention | `attn_dense`(qkv,f16/fp8/int8 PV)、`attn_spark`(可選 off) | dense.cu/chunked.cu | 同上；spark 先標 CUDA-only |
| norm | `rmsnorm`、`layernorm_mod`(t-modulated) | norm.h 自由 launch | 同上 |
| activation | `swiglu`(+quant 變體) | swiglu kernels | 同上 |
| elementwise | `add_scaled`、`modulate`(FiLM)、`rope_apply` | 各自由 kernel | 同上 |
| data | `memcpy_h2d/d2h`(pinned)、`heap_*`(resident/park) | ring.cpp/heap.cu/os.cpp | 各家原生等價 |
| codec | `vae_dec_video/audio`(整塊 backend op，粒度=整解碼器呼叫) | codecs.cpp | v1 允許 backend 宣告 codec=unsupported → CPU 走簡化路徑僅供 oracle |

粒度口訣：**linear/attn 到 kernel 語意層；norm/act/elem 到函數層；VAE 到整块層**。
（避免把 35 個 VAE 小 kernel 全抽介面——第一階段代價不對稱。）

## 落地改造計划（最小修改優先）

- 階段 1（≈1 週工作量）：`include/h3/backend.h`（op 表結構＋opaque 型別）；`linear.cpp` 的 switch
  改為 `backend_linear()` 直通表；h3-bench 基線對拍（≤3% 閘）。
- 階段 2：norm/act/rope/modulate 進表（同一 switch 模式機械化）；`hHeap`/`hStream` 邊界化。
- 階段 3：CPU backend（複用 `tests/l0/nvfp4_oracle.h` 參照實作升格為 product 路徑）；
  CMake `-DTELA_BACKENDS=cpu,cuda` 開關（X01(d) 阻礙點全在 CMakeLists 單檔，改造面收斂）。
- 階段 4：Vulkan backend（交 Hermes-Debian × S24U dsh-go，走 X07 交接）；Metal 其後。

## 速度退化防禦點

- 熱路徑禁 new/禁 std::function/禁虛繼承；op 表＝ POD 直接嵌 engine ctx。
- kernel _launch_ 本身不動：CUDA backend 的函數體＝現行 launch 碼包一層 static inline。
- benchmark 协议：基線 = 本檔落地前 h3-bench --coverage + --load 60s 兩口徑（已留檔 `rd/logs/bench-coverage.log`），
  每階段後重跑同 case；P50 對比，退化 >3% 的 op 群退回直接调並記錄原因。

## 數值對拍契約（X05 掛鉤）

- 每 op 提供 CPU oracle（固定輸入向量＋golden 輸出，L0 框架擴充）；
- 容差分級：bf16 ≤ 1ulp(輸出域)；int8/w4a8 路徑 ＝ 量化誤差預算(給 golden 用 dequant-fp32 計算)；
  nvfp4 同理；fast_math 影響的 transcendental（exp/rsqrt）單獨給 2ulp 擴充預算。
- Vulkan/CPU/Metal 跨平台 PASS 判定 = 同輸入逐 op max-abs-err ≤ 容差 ＋ 端到端 block 輸出 hash（fp16-round 後）一致率 ≥ 門檻。
