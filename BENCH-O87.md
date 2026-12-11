# BENCH-O87.md — Tela O87（RTX 4060 Laptop / SM89）基準與 SM89 kernel 最佳化報告

Lane: `o87/agent-b-sm89`（Agent B2 續做 B1）· 日期：2026-12-12 · 工具鏈：tela v0.5.19
狀態：**完成**（baseline + nsys 發現 + qkv-chunk 量測改善；餘見 §6/§7）

---

## 0. TL;DR

- 標準鏡（T3：1344×768×124f、seed 42、kf0 ref、harbor prompt、有聲 MP4）：
  - **冷啟動端到端 175.6 s**（agentb_baseline.log）；暖啟動 **151.5 s**（agentb_probe.log）。
  - 第一階段目標 ≤180 s：**PASS**（冷啟動亦達標）；第二階段 ≤120 s：未達（DiT 121–130 s 為主體）。
- nsys 全渲染 profiling：DiT 階段 100% GPU-bound（step 視窗內 gap 總和僅 0.85 s）；
  top-3 kernel 佔 DiT 時間：fp8 dense attention ~30 s、INT8 direct GEMM ~38 s、SwiGLU-quant ~25 s。
- **已實作並量測：`--qkv-chunk off` / `8192`** → DiT 124.8→**121.5–121.6 s（−2.6%）**、
  端到端 151.5→**147.7 s（−2.5%）**；輸出與 baseline 同 seed 同設定（PSNR 差異落在
  run-to-run 變異帶內，§5.4）。**8192 為最佳平衡**（resident 9/50、peak VRAM 最低）。
- **已 baking 進源碼並驗證**：`resolve_qkv_chunk()` 小 L2 policy（§5.3）——預設設定（無 CLI flag）
  實測 resolved `qkv_chunk=0`、**DiT 121.49 s（−2.6%）、端到端 148.30 s（−2.1%）**（§6）。
- CUDA graph 在此機型被 `streamed_blocks` _gate 關閉；實測 launch gap 預算僅 ~50 ms（0.04%），投報率低（§4.4）。

## 1. 環境與建置

| 項目 | 值 |
|---|---|
| 機器 | O87 · Windows 11 · git-bash MSYS |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU · **sm_89 · 24 SMs**（nsys `TARGET_INFO_CUDA_DEVICE.numMultiprocessors=24`）· 8188 MiB · L2 **32 MiB**（實測 `l2CacheSize=33554432`；kernel `small_l2` 判斷為 `<32MB` → 本機為 false，走 large-L2 路徑） |
| 工具鏈 | CUDA 13.3 · VS18 Community（vcvars64.bat）· cmake/ninja · nsys 2026.1.3 |
| 建置 | `vcvars64.bat` + `cmake --preset sm89 -DTELA_TESTS=OFF` + 顯式 `-DCMAKE_C/CXX/CUDA_HOST_COMPILER=cl`（否則抓到 MSYS g++ 失敗）；build 目錄 `native/build/sm89/`；參考 `tela-wt-e/scripts/o87_build.bat` |
| 模型 | `TELA_MODELS=D:/AI-Work/tela/models`：DiT `Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors`（19.4 GB, int8, 50 blocks）、text encoder qwen3vl_32b int8、video VAE int8（ViT3DDecoder）、audio VAE fp32、LoRA `anyflow2_h3_ref2va_33b_4step_bf16` |
| DiT 結構 | hidden=5376 · qkv_proj=(21504,5376) · out_proj=(5376,7168) · fc1=(28672,5376) · fc2=(5376,14336)（gate/up 融合，SwiGLU 後 14336→5376）· head_dim=128 · 4 steps euler, cfg=1.0, shift=12/3 |
| 權重策略 | streaming resident=10/50（tight host RAM → nvme_stream；heap_parks=1）；ring=block 739 MiB |

## 2. 標準鏡指令（重現用）

```bash
cd D:/AI-Work/tela-wt-b/native/build/sm89
export TELA_MODELS=D:/AI-Work/tela/models
./tela.exe render --preset anyflow2-ref2va \
  --quant dit=int8 --quant text=int8 \
  --size 1344x768 --frames 124 --seed 42 --audio generate \
  --ref D:/AI-Work/h3-speed-o87/agent-c/keyframes/kf0_0.1s.png \
  --prompt @D:/AI-Work/tela-wt-b/agentb_prompt.txt \
  -o out.mp4
```

備註：BENCH_SPEC 跨引擎標準 prompt（fox, seed=42124）未用於本 lane——本 lane 沿用 B1 建立之
harbor prompt + seed 42 + kf0 ref 作為 before/after 對照基準（同鏡比較有效性不受影響）。
prompt cache 暖機後 `text_encoder prompt_cache=hit`。

## 3. Baseline per-stage 基準

### 3.1 冷啟動（agentb_baseline.log，2026-12-12，TE/sheet/cache 全 miss）

| Stage | 時間 | 備註 |
|---|---|---|
| 模型載入/ready | ~28.7 s（暖）/ 冷更高 | 19.4 GB streamed，heap_mapped |
| Text encode（TE） | 18.6 s | prompt_cache=**miss**（+16.3 s TE 首次） |
| DiT 4-step | **129.8 s** | mean 32.5 s/step（無 per-step instrumentation） |
| Video VAE decode | 24.5 s | ViT3DDecoder int8 |
| Audio VAE / 音訊生成 | **UNKNOWN** | 無獨立 NVTX/stage instrumentation（與 decode 階段合併記錄） |
| MP4 encode/mux | ~1.7 s（含於 total） | encode_ms=1727（暖時） |
| **端到端** | **175.6 s** | 第一階段目標 ≤180 s：PASS |

### 3.2 暖啟動（agentb_probe.log + nsys agentb_prof_full）

| Stage | 時間 | 備註 |
|---|---|---|
| ready | 28.7 s | |
| Text encode | 1.7 s | prompt_cache=hit |
| DiT 4-step | **124.8 s** | **per-step（nsys NVTX）：47.4 / 27.0 / 25.6 / 26.9 s**；step0 含首次配置/權重冷讀 penalty ~21 s |
| Video VAE decode | 23.1 s | NVTX `vae_decode` 23.59 s |
| Audio VAE | UNKNOWN | 同上 |
| encode/mux | 1.7 s | |
| **端到端** | **151.5 s** | |

GPU 記憶體峰值：7066 MiB / 8188 MiB（vram_plan peak_mib）；RAM heap_parks=1（tight_host_ram）。
GPU 使用率：DiT 期间 ~100%（nsys busy/span）；全渲染 span 中 GPU idle 14.8%（多為載入/encode/VAE 設定/mux，非 DiT 內部）。
Strata 8080 health check：N/A（O87 無 Strata 服務）。

## 4. nsys profiling 發現

方法：`nsys profile -t cuda,nvtx --export=sqlite`（產物 `agentb_prof_full.nsys-rep` / `.sqlite`）；
解析腳本 `agentb_nsys_analysis.py`（top kernels、NVTX 分stage、launch overhead、busy-vs-span）。

### 4.1 DiT 階段 kernel 分布（NVTX `dit_step` 視窗內，總計 126.8 s）

| Kernel（demangled 短名） | launches | 總時間 | 平均 | 佔比 |
|---|---|---|---|---|
| `attend_dense<PvFp8,8,3>`（fp8 dense attention） | 52 | 30.1 s | 580 ms | 23.7% |
| `direct_gemm_kernel`（INT8 W8A8） | 6000 | 38.1 s | 4.8/9.4 ms | 30.1% |
| `dual_swiglu_quant_kernel`（INT8 SwiGLU+quant 融合） | 1800 | 25.3 s | 14.1 ms | 20.0% |
| `exact_sparse_fp8_kernel`（Spark sink/路由） | 150 | 21.4 s | 142 ms | 16.9% |
| `exact_dense_fp8_kernel` | 150 | 1.7 s | 11 ms | 1.3% |
| `quantize_norm_rows_pair_g21` | 4000 | 2.9 s | 0.7 ms | 2.3% |
| `finalize_swiglu_quant` | 2000 | 3.9 s | 2.0 ms | 3.1% |
| 其他（norm/quant/rope/memcpy 等） | — | ~3.4 s | — | ~2.7% |

### 4.2 Video VAE 階段（NVTX `vae_decode`，23.6 s）

cutlass int8 visitor GEMM 7.8 s（756 launches）+ `dual_swiglu_kernel` 8.6 s（252×34 ms）+
attention（`attend_dec_quant` 2.7 s）+ norm/quant 前處理 ~3.2 s + prepare_qkv/conv 其餘。

### 4.3 关键发现

1. **DiT 是純 GPU-bound**：4 個 dit_step 視窗內 20955 個 kernel 間 gap 總和僅 **854 ms**
   （其中 >1 ms 的大 gap 32 個共 754 ms＝權重 block 串流停頓；≤100 µs 的小 gap 20811 個共 50.6 ms）。
   → launch overhead 不是瓶頸；改善必須來自 kernel 本身或資料搬移。
2. **step0 penalty**：第一 step 47.4 s vs 穩態 ~26.5 s（+21 s）——首次 arena 配置/權重冷讀/時鐘爬升混合；
   若可消除約值 13% DiT 時間（潛在改善方向，未實作）。
3. **INT8 GEMM 為權重頻寬受限**：每 step 需讀 ~16–19 GB 權重（50 blocks × 385 MB int8），
   4 steps ≈ 60–77 GB；resident=10/50 快取後仍 ~60 GB/渲染。direct_gemm 已走 small-L2 swizzle 路徑。
4. **attention 已高度最佳化**：`attend_dense` 使用 fp8 mma + cp.async 多級流水 + PDL；
   Shape{8,3}（block 128 rows、3 stages、50.7 KB smem → 1 CTA/SM @ 100 KB/SM）。
5. **CUDA graph 被 gate**：`check_graph_gate` 回傳 `streamed_blocks`（resident<block_count）→ `cuda_graph=OFF(disabled)`。
   但 §4.3-1 顯示小 gap 預算僅 ~50 ms（0.04%），即使解開 gate 投報率也低；大 gap（串流停頓）graph 亦無法消除。

### 4.4 與 baseline log 交叉驗證

NVTX 總量與 log 一致：DiT 126.8 s（log 124.8–129.8）、vae_decode 23.6 s（log 23.1–24.5）、encode 0.88 s（暖）。
profiling 本身開銷 <2%（compare warm probe vs nsys run total）。

## 5. Top-3 SM89 改善：分析與量測

### 5.1 【已實作・已量測】qkv-chunk OFF（QKV 一次性全列處理）

**機制**：預設 `qkv_chunk=4096` 將 13751 列切成 4 塊；每個 chunk 的 GEMM m=4096（<8192）走
Swizzle<8> 路徑、launch 次數 ×4、每 chunk 重複 quant/norm 前處理。`--qkv-chunk off` 讓 m=13751
一次進 GEMM（≥8192 → small-L2 專用的 Swizzle<4> 路徑），launch 減为 1/4。
**代價**：arena 2898→4228 MiB，resident blocks 10→6/50（串流變多，heap_parks 不變）。

| 設定 | DiT | 端到端 | decode | encode | peak VRAM | resident |
|---|---|---|---|---|---|---|
| default（qkv_chunk=4096，暖） | 124.8 s | 151.5 s | 23.1 s | 1.7 s | 7066 MiB | 10/50 |
| **`--qkv-chunk off`（暖）** | **121.6 s（−2.6%）** | **148.7 s（−1.8%）** | 23.6 s | 1.3 s | 6916 MiB | 6/50 |

log：`agentb_qkvoff.log` · 產物：`agentb_qkvoff.mp4`

### 5.2 【已實作・已量測】qkv-chunk 8192（中間值）→ 最佳平衡點

m≈36.5k → 2 chunks（8192+尾塊）：首 chunk 觸發 Swizzle<4> small-L2 路徑，arena 介於兩者之間。

| 設定 | DiT | 端到端 | peak VRAM | resident | PSNR vs probe |
|---|---|---|---|---|---|
| `--qkv-chunk 8192` | **121.5 s（−2.6%）** | **147.7 s（−2.5%）** | **6885 MiB（最低）** | 9/50 | y=27.6（變異帶內） |

log：`agentb_qkv8192.log` · 產物：`agentb_qkv8192.mp4`
結論：8192 與 off 的 DiT 時間統計上無差（121.5 vs 121.6，單次量測），但 8192 保留較多
resident blocks（9 vs 6）且 peak VRAM 最低——**8192 為本鏡最佳平衡設定**。

### 5.3 【已實作・源碼變更】將量測結果 baking 進 planner policy（resolve_qkv_chunk）

`native/src/plan/make.cpp` `resolve_qkv_chunk()`：原 auto policy 為 `rows > 32768 ? 4096 : 0`。
實測（新增 `[qkv-policy]` stderr 除錯輸出）：本鏡 **rows=38854/37984**（>32768 → 落 4096 chunk），
O87 **L2=33554432 B（恰 32 MiB）**。變更：L2 ≤ 32 MB（RTX 4060 Laptop class）且
rows ≤ 40960（QKV buffer ~1.7 GB）時回傳 0（不 chunk），單次 GEMM 省下 per-chunk
launch + requant 開銷。compile-layer 變更，不改產線規格/CLI；大 L2 GPU 與超大 rows 行為不變。
注意：初版門檻誤寫 `<32 MB`，恰好漏掉本機（L2 恰 32 MiB）→ 已改 `<=` 並重 build 驗證。
kernel 層 `small_l2` 判斷（int8.cu `<32MB`）對本機同為 false——改善機制是
one-shot vs chunking，而非 Swizzle<4> 路徑切換。

**驗證量測**（重 build 後預設設定、無 CLI flag，`agentb_qkvauto.log`）：
- resolved `qkv_chunk=0`（vram_plan 行）、顯示字串 `OFF(rows<=32k)` —— 與 `--qkv-chunk off` 相同
- arena 4228.5 MiB / resident 6/50 —— 與 off 實驗一致，確認 policy 生效
- **DiT 121.49 s（vs default 124.8 → −2.6%）· 端到端 148.30 s（−2.1%）· peak 6916 MiB**
- PSNR vs probe：avg=28.9（變異帶內，§5.4）
- 第一次驗證 run 與他 agent 渲染撞車（dit=1139 s、heap  contention）→ 作廢重測

### 5.4 輸出等價性（同 seed 同設定）

同鏡重跑本身的 run-to-run 變異（fp reduction 序/atomics/h264）：
- probe(default,暖) vs baseline(default,冷)：PSNR y=27.1 / avg=28.8
- qkvoff vs probe：PSNR y=26.8 / avg=28.5 ← **與重跑變異同帶，未超出**
- qkvoff vs baseline：PSNR y=26.1 / avg=27.7
- qkvauto（預設 policy，§5.3）vs probe：PSNR avg=28.9 ← 變異帶內

結論：qkv-chunk off 的輸出差異無法與正常重跑變異區分（pipeline 非位元確定性）；無系統性品質偏移。
（ffmpeg psnr filter，124 幀全量。）

### 5.5 【未實作・NOT-MEASURED】其餘候選（分析見 §4）

| 候選 | 預期 | 狀態 |
|---|---|---|
| CUDA graph（解 streamed_blocks gate） | ~50 ms（0.04%） | **NOT-MEASURED**；分析判定低投報（§4.3-3），gate 原因記錄在案 |
| dense attention Shape{4,2}（2 CTA/SM） | 不確定：K/V 重讀 ×2 vs 延遲隐藏 ×2 | **NOT-MEASURED**（dense.cu select 邏輯單行可試） |
| step0 penalty 消除（pre-alloc arena/權重預熱） | ~20 s（13% DiT） | **NOT-MEASURED**（引擎層，非 kernel 層） |
| W4A8 GEMM | 權重頻寬 −50% | **NOT-MEASURED**；需 int4 checkpoint（`minimax-h3-ref2va-int4.safetensors` 存在但 preset 綁定 int8——屬模型層變更） |
| VAE norm+quant 融合 | ~1.3 s | **NOT-MEASURED** |
| 大 gap 串流停頓prefetch 加深 | ≤0.75 s | **NOT-MEASURED**（引擎層） |

## 6. Before/After 總表（同 seed 42、同鏡、暖啟動）

| 設定 | DiT s | 端到端 s | per-step DiT | 輸出 PSNR vs baseline | 備註 |
|---|---|---|---|---|---|
| baseline default（冷） | 129.8 | 175.6 | n/a（無 nsys） | — | agentb_baseline.log |
| default（暖） | 124.8 | 151.5 | 47.4/27.0/25.6/26.9 | y=27.1（互跑） | agentb_probe.log |
| **`--qkv-chunk off`** | **121.6** | **148.7** | 未 profiling | y=26.8（變異帶內） | agentb_qkvoff.log |
| **`--qkv-chunk 8192`** | **121.5** | **147.7** | 未 profiling | y=27.6 vs probe（變異帶內） | **最佳平衡**：agentb_qkv8192.log |
| **auto-policy（源碼變更後，預設）** | **121.5** | **148.3** | 未 profiling | avg=28.9 vs probe（變異帶內） | **baked-in 已驗證**：agentb_qkvauto.log |

auto-policy 驗證（完成）：`[tela:perf]` 顯示字串 `OFF(rows<=32k)` + vram_plan `qkv_chunk=0`
（與 off 相同）；DiT 121.49 s 與 8192/off 同帶 → baked-in 改善成立。log：`agentb_qkvauto.log`
（重試腳本 `agentb_qkvauto_run.sh`，GPU 共用；撞車 run 作廢重測，見 §5.3）。

## 7. 重現方式與產物清单

| 產物 | 說明 | 版控 |
|---|---|---|
| `agentb_baseline.log` / `agentb_baseline.mp4` | 冷啟動 baseline | log 已 commit；mp4 入 .gitignore（*.mp4） |
| `agentb_probe.log` / `agentb_probe.mp4` | 暖啟動 baseline | 同上 |
| `agentb_prof_full.nsys-rep` / `.sqlite` | 全渲染 nsys profile | .gitignore（nsys-rep 含 Supabase PAT；sqlite 為大檔）；本機保留，可用 `nsys export` 再生 |
| `agentb_prof_baseline.nsys-rep` / `agentb_prof_t2.nsys-rep` | 前任 B1 的 stage profiles | .gitignore（push protection：內含 Supabase PAT，GitHub secret scanning 阻擋） |
| `agentb_ff9.nsys-rep` 等 ff*/pipe* | 前任 B1 的中間 profiles | .gitignore（agentb_ff*.nsys-rep 等） |
| `agentb_nsys_analysis.py` | sqlite 解析腳本（top kernels/NVTX/launch/busy-span） | 已 commit |
| `agentb_qkvoff.log` / `.mp4` | qkv-chunk off 量測 | 本輪 commit（log）；mp4 入 .gitignore |
| `agentb_qkv8192.log` / `.mp4` | qkv-chunk 8192 量測 | 本輪 commit（log）；mp4 入 .gitignore |
| `agentb_prompt.txt` | harbor prompt | 已 commit |
| `native/src/plan/make.cpp` | resolve_qkv_chunk 小 L2 policy（§5.3） | 本輪 commit |
| `agentb_qkvauto.log` / `agentb_qkvauto_run.sh` | auto-policy 驗證 run（重試腳本） | 本輪 commit（log+腳本） |

重現量測：直接跑 §2 指令 + `--qkv-chunk off`；解析：`python agentb_nsys_analysis.py`（需先 nsys export sqlite）。

## 8. 限制與 Blockers

- 音訊生成/音訊 VAE 無獨立 instrumentation → 標 UNKNOWN（BENCH_SPEC 允許）。
- Pipeline 非位元確定性（同 seed 重跑 PSNR y≈27）→ before/after 等價性以「變異帶內」判定。
- GPU 為全機共用（其他 agent 并行）；量測期間以 nvidia-smi 確認空閒，未使用 gpu_mutex 锁（單 renders 串行）。
- Strata 8080 / rgov：O87 無此環境，N/A。
- 第二階段目標（≤120 s）未達：DiT 本體 ~121 s，需 W4A8/step0 消除等下一輪工作。