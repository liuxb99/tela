# LOWVRAM-O87 — 8GB 低顯存正式設定（RTX 4060 Laptop, SM89）

Agent C lane 產物。量測環境：O87（Windows 11, 32GB RAM, RTX 4060 Laptop 8GB GDDR6,
SM89, OpenCL backend, cl 19.51 + CUDA 13.3）。引擎：自建 `native/build-o87c/tela.exe`
（sfumato tela 0.5.19, abi v5，pin-cl recipe：vcvars64 + `-DCMAKE_C/CXX/CUDA_HOST_COMPILER=cl`，
见 `native/build_o87c.bat`）。

量測方法：`native/o87c_sweep/sweep_runner.py`（NVML 0.5s 取樣 VRAM/RAM/PCIe +
解析 perf log 的 per-stage 時間）。所有 run：preset `anyflow2-ref2va`、seed 42124、
`--audio generate`、ref2va + 統一 fox prompt、960×544×124f 或 1344×768×124f。
`engine_peak` = 引擎自報 peak_mib；`samp_peak` = NVML 取樣峰值；兩者差異為取樣間距誤差。

## 1. Sweep 結果（960×544×124f，INT8 stack，rc=0）

| config | resident | VRAM peak (MiB) | RAM peak (MiB) | PCIe TX peak (MiB/s) | enc s | DiT s | VAE s | total s | spill |
|---|---|---|---|---|---|---|---|---|---|
| s0 預設 auto | 11/50 | 7092 | 21567 | 10491 | 12.75* | 53.5 | 14.5 | 82.6 | 1 |
| s1 `--vram-budget 6gb` | 7/50 | 5612 | 21433 | 16150 | 1.5 | 53.7 | 14.4 | 70.5 | 1 |
| s2 `--vram-budget 5gb` | 4/50 | 4502 | 21799 | 12201 | 1.4 | 53.5 | 15.0 | 71.6 | 1 |
| s3 `--vram-budget 4gb` | 2/50 | 3762 | 22372 | 15071 | 1.5 | 54.5 | 15.0 | 72.4 | 1 |
| s4 pinned off (`H3_HOST_PIN_LIMIT_MB=0`) | 11/50 | 7092 | 21192 | 9926 | 2.4 | 54.8 | 15.4 | 74.0 | 1 |
| s5 preload on (`--preload-codecs on`) | 11/50 | 7092 | 21374 | 7134 | 1.5 | 54.3 | 14.8 | 72.0 | 1 (degraded→disk) |
| s6 `--ram-budget 20gb --spill-dir <nvme>` | 11/50 | 7092 | 21328 | 6574 | 1.5 | 53.1 | 15.3 | 71.7 | 1 |

\* s0 的 enc=12.75s 含首次 cold page-cache（TE 權重從 NVMe 冷讀）；s1 起暖 cache 為 ~1.5s。
此為一次性 artifact，非設定差異。

### 判讀

1. **串流在 8GB 上完全有效且幾乎免費**：resident blocks 11→7→4→2（auto→6gb→5gb→4gb），
   DiT 時間 53.5→53.7→53.5→54.5s（±2% noise）。PCIe 搬運被 ring prefetch 完全 hiding。
   → **VRAM 峰值可從 7.1GB 壓到 3.8GB 而不付速度代價**。
2. **pinned on/off 無顯著差異**（74.0 vs 70-82s，noise 內）；pin off 時 RAM peak 略低
   （21192 vs 21567）。32GB RAM 機器上 pin 限額默认 ~14GB 已足夠；设 0 不會崩但無收益。
3. **`--preload-codecs on` 在 32GB RAM 下降級為 disk preload**（host_fits_codecs 需要
   >36GB），PCIe 下降（7134 vs 10491）但總時間無改善 → O87 保持 off。
4. **`--ram-budget 20gb` + 顯式 spill-dir**：RAM peak 與預設相同（~21.3GB），稍低 PCIe，
   時間持平。預設已自動 spill（weight_spill=1, reason=tight_host_ram），顯式設定只是可控性。
5. **TE 27GB int8 在 32GB RAM 下必然觸發 NVMe weight spill**（每個 run 都有 spill 事件，
   但 render 總時間仍 ~70-82s，spill 開銷被 amortize）。解法見 §3 INT4 TE。
6. **Prefetch on/off**：ring buffer prefetch（`core/ring.cpp` Ring::prefetch）為常駐機制、
   無獨立開關；user-facing 對照為 `--preload-codecs`（s5）→ neutral。串流 hiding 效果
   由 s1-s3 證明（resident 11→2 而 DiT 時間持平）。

## 2. INT8 convrot vs INT4 W4A8（1344×768×124f + audio + MP4，seed 42124）

| run | 設定 | resident | VRAM peak (eng/samp MiB) | RAM peak | PCIe TX peak | enc s | DiT s | VAE s | total s | spill |
|---|---|---|---|---|---|---|---|---|---|---|
| t0 INT8 base | preset int8 convrot DiT+TE | 2/50 | 4117/**8169** | 30314 | 61280* | 3.6 | 312.2 | 58.0 | 379.6 | 1 |
| t1 INT4 DiT | `--checkpoint minimax-h3-ref2va-int4 --quant dit=w4a8`（TE 仍 int8） | 15/50 | 6880/6938 | 25156 | 10294 | 1.9 | **152.9** | 23.6 | **181.2** | 0 |
| t2 int4 DiT + `text=int4` | 同 t1 + `--quant text=int4`（注意：仍載入 int8 TE 檔，僅降精度） | 15/50 | 6880/6938 | 27362 | 7952 | **317.0** | 165.4 | 24.4 | 533.2 | 0 (text_ev=1) |
| t3 全 INT4 | 同 t1 + `--quant text=w4a8`（載入 14.7GB int4 TE 檔） | 15/50 | 6880/6938 | 26995 | — | 16.0 | 155.4 | 24.2 | 200.1 | 0 (text_ev=1) |

\* t0 的 PCIe TX 61280 MiB/s 超過 Gen4 x8 理論值（~15.7 GiB/s）→ NVML 計數器在重 spill
負載下高估；Relative ordering 仍可用（t0 串流最兇：resident 2/50 + RAM 30.3GB 近溢位）。

### 判讀

1. **INT4 W4A8 DiT 是 8GB 機上的明確勝利**：DiT 312→153s（2.04×），總時間 380→181s
   （2.10×），RAM peak 30.3→25.2GB（脱离溢位邊緣，spill 1→0），VRAM 峰值反而較高
   （6.9 vs 8.2GB samp — int8 base 的 NVML 峰值含 spill 緩衝；引擎自報 4117 vs 6880）。
2. **INT8 base 在 1344×768 下 RAM 压力極大**：30314/32768 MiB（92.5%），TE 27GB +
   DiT 串流緩衝 → NVMe weight spill 不可避免，且 PCIe/DRAM 瓶頸拖慢一切。
3. **`--quant text=int4` 是陷阱**：source（`models/h3/options.cpp` L81）顯示它只把 TE
   精度設為 int4，但 default file 仍是 27GB int8 convrot 檔 → 每次 encode 都要
   on-the-fly requant，encode 3.6→317s。**要真正換檔必須用 `--quant text=w4a8`**
   （L82：default file = qwen3vl_32b_minimax_h3_int4.safetensors，14.7GB）。
4. **全 INT4（t3）不是最佳解**：text=w4a8 換載 14.7GB int4 TE 檔後，encode 1.9→16.0s
   （w4a8 TE 路徑較慢 + 1 次 text eviction）、RAM peak 25.2→27.0GB、total 181→200s。
   DiT 時間相同（155 vs 153s，同一 int4 checkpoint）。→ **8GB 機上最佳組合是
   INT4 DiT (w4a8) + 預設 INT8 TE（t1）**：TE 27GB 檔的 RAM 壓力已被 int4 DiT 騰出的
   空間吸收（RAM 25.2GB、spill 0）。int4 TE 檔只在磁盘空間極度吃緊時才值得。
5. **品質差異（frame PSNR proxy）**：INT8 vs INT4 W4A8 同 seed 同 prompt 的輸出
   PSNR ~15-16dB（MAD 26-32），與同影片相鄰 0.5s 帧的時間基線（18.9dB）同量級 →
   差異主要來自**取樣軌跡發散**（4-step 蒸馏對權重精度敏感），非单纯色偏/塊狀偽影。
   結構與內容一致（同 ref、同 prompt、同 seed），但**像素級不可復現** — INT4 是
   「不同但同分佈的 sample」，不能當 INT8 的無損替代；評估品質須肉眼驗收 mp4。

## 3. 推薦正式設定（8GB O87）

### 3a. 首選：INT4 DiT (W4A8) + 預設 INT8 TE（1344×768 全規格，實測 total 181s）

```bat
set TELA_MODELS=D:\AI-Work\tela\models
D:\AI-Work\tela-wt-c\native\build-o87c\tela.exe render ^
  --preset anyflow2-ref2va ^
  --checkpoint minimax-h3-ref2va-int4.safetensors ^
  --quant dit=w4a8 ^
  --size 1344x768 --frames 124 --seed 42124 ^
  --audio generate ^
  --prompt @prompt.txt ^
  --ref reference.png ^
  -o out.mp4
```

- **不要加 `--quant text=w4a8`**：實測全 INT4（t3）total 200s > 本組合 181s —
  int4 TE 檔 encode 較慢（16.0 vs 1.9s）且 RAM peak 更高（27.0 vs 25.2GB）。
  INT8 TE 的 27GB RAM 壓力已被 int4 DiT 騰出的空間吸收（RAM 25.2GB、spill 0）。
- **不要加 `--quant text=int4`**：陷阱（§2 判讀 3）— 仍載入 int8 TE 檔但 on-the-fly
  requant，encode 317s、total 533s。
- DiT int4 W4A8 vs INT8：312→153s（2.04×）、total 380→181s（2.10×）、RAM 30.3→25.2GB。
- 品質備註：同 seed 輸出與 INT8 像素級不同（PSNR ~16dB，軌跡發散）— 內容/結構一致，
  正式使用前肉眼驗收 mp4。

### 3b. 備選：INT8 convrot stack（需要與既有 INT8 基準完全一致時）

```bat
set TELA_MODELS=D:\AI-Work\tela\models
D:\AI-Work\tela-wt-c\native\build-o87c\tela.exe render ^
  --preset anyflow2-ref2va ^
  --quant dit=int8 --quant text=int8 ^
  --vram-budget 5gb ^
  --size 1344x768 --frames 124 --seed 42124 ^
  --audio generate ^
  --prompt @prompt.txt ^
  --ref reference.png ^
  -o out.mp4
```

- INT8 @1344×768：RAM peak 30.3/32.8GB（92.5%）→ NVMe weight spill 不可避免但可存活；
  total ~6.4 分鐘。960×544 則 ~70-82s/鏡、RAM ~21.5GB、無壓力。
- `--vram-budget 5gb`：peak 4.5GB，留 3.5GB 給桌面/瀏覽器/其他 agent 共用 GPU，
  DiT 速度不變（sweep 實測：resident 11→4 blocks，53.5s 持平）。独占可設 6gb。

### 3c. 通用注意

- 不需要 `--preload-codecs`（32GB RAM 會降級 disk preload，無收益）。
- 不需要顯式 `--ram-budget`（預設自動 spill 正常運作；顯式設定只是可控性）。
- 不需要關 pinned（`H3_HOST_PIN_LIMIT_MB=0` 無收益、RAM peak 僅少 ~400MB）。
- 多 agent 共機時：渲染前 `nvidia-smi` 確認空闲，或用
  `python D:/AI-Work/tela-wt-e/scripts/o87_batch/gpu_mutex.py wait --timeout 3600`。
- 960×544×124f（T2 規格）INT8 實測 total ~70-72s/鏡；1344×768 見 §2。

## 4. 實跑記錄

- sweep harness + 10-run matrix：`native/o87c_sweep/`（driver.sh, sweep_runner.py,
  results.jsonl, logs/, out/*.mp4）
- 所有 run rc=0（含 audio generate + MP4 mux）。

## 5. 更新紀錄

- v1（Agent C 前段）：build + sweep harness + s0-s5 matrix。
- v2：t0/t1/t2（1344×768 INT8 vs INT4 比較）+ 推薦設定初稿。
- v3（最終）：t3 全 INT4 完成 → 發現 t1（INT4 DiT + INT8 TE）優於全 INT4；
  推薦改為 §3a t1 配置；加入 frame PSNR 品質備註；PCIe 單位校正說明。
  全部 14 runs（s0-s6, t0-t3）rc=0。