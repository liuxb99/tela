# O87 Port Manifest — tela AnyFlow2 4-step Ref2VA Production Line

日期：2026-12-12 ・ 分支：`o87/agent-a-port` ・ 上游：sfumato-ai/tela main @857a995 (v0.5.19)
機器：O87 — Windows 11、RTX 4060 Laptop 8GB (Ada, sm_89)、driver 610.62、CUDA Toolkit 13.3、
VS 18 Community + BuildTools、cmake 4.4.2 + ninja、ffmpeg/ffprobe 在 PATH、RAM 32GB、D: 1.8TB free。

本 manifest 定義 O87 上已驗證之 tela AnyFlow2 4-step 產線：模型、建置、精確 render 命令、
inherit 自 ODA/Debian 之參數與驗收標準（`D:/AI-Work/h3-speed-o87/agent-c/REPORT.md`、`BENCH_SPEC.md`）。

---

## 1. 模型清單與來源

模型根目錄：`D:/AI-Work/tela/models`（= `TELA_MODELS`，渲染前 `export TELA_MODELS=D:/AI-Work/tela/models`）。
下載腳本：`D:/AI-Work/tela/models-dl.sh`；進度 log：`D:/AI-Work/tela/models-dl.log`（完成標記 `[dl] done`）。

| 檔案（相对 TELA_MODELS） | 大小 | HF 來源 repo | 用途 |
|---|---|---|---|
| `diffusion_models/Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors` | ~21 GB | `WarmBloodAban/Minimax-h3_Singularity` | **preset anyflow2-ref2va 之 base DiT（INT8，正式產線）** |
| `diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors` | ~21 GB | `Comfy-Org/MiniMax-H3` | 备选 base DiT（INT8 全 fidelity） |
| `diffusion_models/minimax-h3-ref2va-int4.safetensors` | ~11.8 GB | `sfumato-ai/MiniMax-H3-INT4` | 低 VRAM 备选（`--quant dit=w4a8`，LoRA 需 `:branch`） |
| `text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors` | ~27 GB | `Comfy-Org/MiniMax-H3` | **預設 text encoder（INT8）** |
| `text_encoders/qwen3vl_32b_minimax_h3_int4.safetensors` | ~14.7 GB | `sfumato-ai/MiniMax-H3-INT4` | 低 RAM 备选（W4A8） |
| `vae/minimax_h3_video_vae_int8_convrot.safetensors` | — | `Comfy-Org/MiniMax-H3` | Video VAE（內含 F16/F32 encoder + INT8 decoder；FP16 檔缺失時自動 fallback） |
| `vae/minimax_h3_audio_vae_fp32.safetensors` | — | `Comfy-Org/MiniMax-H3` | BigVGAN Audio VAE（完整音訊必要） |
| `loras/anyflow2_h3_ref2va_33b_4step_bf16.safetensors` | 2.78 GB | `sfumato-ai/AnyFlow2-H3-safetensors` | **AnyFlow2 4-step Ref2VA basis LoRA（`:1.0:fold`）** |
| `loras/anyflow2_h3_t2va_33b_4step_bf16.safetensors` | 2.78 GB | `sfumato-ai/AnyFlow2-H3-safetensors` | AnyFlow2 4-step T2VA basis LoRA（備用） |

備註：`minimax_h3_video_vae_fp16.safetensors`（5.2 GB）可選；int8_convrot 已內含 encoder，未下載不影響。

## 2. 建置（O87 實測）

源碼建置（MSVC + sm89）— **注意：必須显式指定 `cl`**，否则 CMake 會抓到 PATH 上壞掉的
MSYS `g++`（`C:/msys64/ucrt64/bin/g++.exe`）而 configure 失敗：

```bat
:: build_tela.bat（git-bash: cmd /c build_tela.bat）
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"
cd /d D:\AI-Work\tela-wt-a\native
cmake --preset sm89 -DTELA_TESTS=OFF -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl -DCMAKE_CUDA_HOST_COMPILER=cl
cmake --build build/sm89
```

- preset `sm89`（`native/CMakePresets.json`）：`CMAKE_CUDA_ARCHITECTURES=89`、Release、Ninja、
  binaryDir `native/build/sm89`。`TELA_TESTS=OFF` 省建置時間（CPU 測試另行執行）。
- CUDA 13.3 + MSVC 19.51（VS18）已通過 compiler identification。
- 產物：`native/build/sm89/` 下之 `tela` 執行檔（以 `find native/build/sm89 -name 'tela*.exe'` 確認）。
- 备选：portable release（`irm https://.../install.ps1 | iex`，fatbin sm_86/89/120/121）— 若源碼建置受阻时使用，須如實記錄。

## 3. 固定規格（不得擅降）

**H3 Ref2VA、AnyFlow2 4-step、1344×768、124 frames、完整音訊、MP4、原生 C++/CUDA（tela 二進位）。**
正式執行環境不依賴 Python/PyTorch/ComfyUI/ComfyX。不得為省顯存或提速擅自降解析度/幀數/品質/取消音訊。

GPU 節制：渲染前 `nvidia-smi` 檢查（Strata PolyStrata HTTP :8080 可能在跑）；全機同時只允許一個 tela render。

## 4. 正式產線 render 命令（T3：1344×768×124f 有聲 MP4）

```bash
export TELA_MODELS=D:/AI-Work/tela/models
# 假設 tela 已建置（路徑以实际 find 結果替換）
TELA=D:/AI-Work/tela-wt-a/native/build/sm89/<tela exe 路徑>

"$TELA" render --preset anyflow2-ref2va \
  --quant dit=int8 --quant text=int8 \
  --ref /abs/guide_or_sheet.mp4 \
  --audio forced \
  --size 1344x768 --frames 124 --seed 42124 \
  --prompt @/abs/prompt.txt \
  -o /abs/out_t3.mp4
```

- `--preset anyflow2-ref2va`（`native/presets/anyflow2-ref2va.txt`）自動設定：
  checkpoint=`Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors`、
  `lora=anyflow2_h3_ref2va_33b_4step_bf16.safetensors:1.0:fold`、
  `sampler=euler`、`cfg=1.0`、`shift=12/3`、`steps=4`、`spark=on`。
- 官方 knots（自動）：`1.0,0.968944,0.905660,0.705882,0.0`（ref2va）；T2VA：`1.0,0.967742,0.9,0.666667,0.0`。
- 音訊：guide 有聲 → `--audio forced`（逐字複用）；guide 無聲 → `--audio generate`；外部音軌 → `--audio /abs/voice.wav`。
- 8GB VRAM laptop：必要时可加 `--vram-budget 5500mb`（display 共享約扣 500MB）或
  `--ram-budget`+`--spill-dir`（32GB RAM 通常不需要）。**不得**因此降 size/frames/音訊。
- T2VA 變體：`--preset anyflow2-t2va --checkpoint <fl2va int8>`（無 ref）。

## 5. 煙霧測試命令（低解析度，含音訊+MP4）

```bash
"$TELA" render --preset anyflow2-ref2va \
  --quant dit=int8 --quant text=int8 \
  --ref /abs/smoke_ref.png \
  --audio generate \
  --size 480x256 --frames 33 --seed 42 \
  --prompt @/abs/smoke_prompt.txt \
  -o /abs/smoke_out.mp4
# 驗證：ffprobe 確認 H.264 影片串流 + 音訊串流存在
ffprobe -v error -show_entries stream=codec_type,codec_name -of csv /abs/smoke_out.mp4
```

480×256 為 32 的倍數（480=15×32、256=8×32）；33 frames 符合 (4n+1) 影格規則。

## 6. Inherit 自 ODA/Debian 之驗證數據與參數

來源：`D:/AI-Work/h3-speed-o87/agent-c/REPORT.md`、`RESULTS/c.jsonl`、`BENCH_SPEC.md`。

- **AnyFlow2 本質**（Agent C PoC-1，PASS）：128-basis continuous horizon head；tela `horizon_basis.cu`
  之 `raw_time`/`segment_integral`/`coeffs` 已純 Python 移植驗證 — partition-of-unity（每步係數和=1.0）、
  全非負、argmax 隨 sigma 下降移動（34→69→105→126/128）；host coeff 預算 ~0.08ms/step。
- **官方 knots**：ref2va `1.0,0.968944,0.905660,0.705882,0.0`；t2va `1.0,0.967742,0.9,0.666667,0.0`；
  `--steps 6`/`8`  officially 支援（knots 自動重排）。
- **Ada (sm_89) 精度護欄**：`dit=w4a8|int8`、`attn=fp8|int8`；**拒絕** `nvfp4`/`nvfp4a8`/`attn=fp4`（Blackwell 限定）。
- **LoRA fold vs branch**：INT8/BF16 base 用 `:fold`（零 runtime 成本，preset 已設定）；INT4/NVFP4 base 用 `:branch`。
- **Spark**：`--spark on` 預設 `topk 0.2 / warmup 0.2 / min-rows 12288 / tau 1.0`；<12,288 rows 自動回退 dense。
- **mmh3 Metal 對照基線**（Agent C PoC-2）：480×256×33f 2-step PDMD+Sol：TE 20.0s、DiT load 13.2s、
  steps 5.3s+1.3s、VAE dec 1.7s/1.6s — 供 O87 4-step 對比參考（不同硬體，僅量級參照）。

## 7. 驗收標準（BENCH_SPEC v1 inherit）

| Tier | 解析度 | 幀數 | 音訊 | 備註 |
|---|---|---|---|---|
| T1 | 768×448 | 49 | 有 | 社群跑分重現層 |
| T2 | 960×544 | 124 | 有 | 跨引擎比較層（標準 prompt、seed=42124） |
| T3 | 1344×768 | 124 | 有聲 MP4（AAC 或同等） | 最終速度目標層 |

- 速度目標（T3 端到端）：第一階段 ≤180s；第二階段 ≤120s；第三階段 ≤90s；第四階段挑戰 ≤60s。
- 標準 prompt（T2/T3，seed=42124）：
  `Nature documentary shot: a red fox trotting along a forest trail in golden morning light, dappled sunlight through leaves, gentle handheld camera following the fox, leaves drifting down, ambient forest sounds, birdsong, cinematic shallow depth of field, 24fps.`
- 每支影片必填量測：模型載入、TE、逐步 DiT（mean+per-step）、attention（無 instrumentation 記 UNKNOWN）、
  video VAE、audio VAE、MP4 encode/mux、端到端牆鐘、GPU/RAM 起止與峰值、Strata 8080 前後 health。
- 穩定性協議：領先候選連續 10 支 T2，記錄時間漂移/失敗率。
- 結果登記：一行 JSON append 至 `D:/AI-Work/h3-speed-o87/RESULTS/<agent>.jsonl`（格式見 BENCH_SPEC.md）。
- 環境紀律：Strata 8080 全程不停/不重啟/不改設定；heavy 工作前後各做一次 health check。

## 8. O87 煙霧測試結果（2026-12-12 實測，PASS）

- **Build**：源碼建置成功（非 portable release）。MSVC (VS18 Community, cl 19.51) + CUDA 13.3 + preset `sm89`
  （`CMAKE_CUDA_ARCHITECTURES=89`、Release、Ninja、`TELA_TESTS=OFF`）。
  需显式 `-DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl -DCMAKE_CUDA_HOST_COMPILER=cl`
  （否则 CMake 抓到 PATH 上壞掉的 MSYS g++ 而失敗）。產物 `native/build/sm89/tela.exe`。
  `tela doctor`：GPU RTX 4060 Laptop (sm_89) supported、6.9/8.0 GB free VRAM、ffmpeg/ffprobe ok、
  presets 全識別（anyflow2-ref2va/t2va/default/viggle-remake）。
- **煙霧渲染**（480×256、33 frames、`--audio generate`、seed 42、AnyFlow2 4-step ref2va preset）：
  - EXIT=0；輸出 `smoke_out.mp4`（ffprobe 驗證：H.264 480×256 24fps + **AAC 32kHz stereo 音訊串流存在**，1.625s）。
  - 各階段耗時（`[tela:perf]` log 原文）：text encode 18.89s、DiT 4-step 17.66s、video VAE decode 1.53s、
    **total 40.57s**；peak VRAM 6930 MiB；DiT 串流 resident=15/50 blocks（8GB VRAM roofline streaming 如設計作動）。
  - 排程驗證：`schedule source=anyflow2 steps=4 shift=12/3 s0=(1.0000,1.0000) s1=(0.9689,0.8864)` —
    與官方 ref2va knots（0.968944…）一致；LoRA `anyflow2_h3_ref2va_33b_4step_bf16 1.0 fold` 載入成功。
  - 注意：`--frames 33` 輸出 39 frames（音訊驅動之幀數对齐）；`weight_spill reason=tight_host_ram`
    觸發 NVMe 串流（32GB RAM 下 TE 27GB 所致）— 正式 T3 渲染若 RAM 吃緊可加 `--ram-budget`/`--spill-dir` 或
    改用 INT4 TE，但不得降 size/frames/音訊。
- **Strata 8080**：渲染前後 health check 均無回應（HTTP 000，本輪 Strata 未運行）；未觸停/重啟任何服務。
- **模型下載**：`[dl] done` 前已齊 smoke 所需全部（comfy INT8 堆疊 + Singularity + AnyFlow2 LoRAs）；
  INT4 备选堆疊仍在下載（不影響本產線）。