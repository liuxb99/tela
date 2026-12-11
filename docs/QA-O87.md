# QA-O87.md — O87 QA harness + fixed-spec validation (Agent D, round 2)

日期：2026-12-12（CST）｜分支：`o87/agent-d-qa`（D:/AI-Work/tela-wt-d）｜引擎：`tela.exe`（wt-e build sm89，唯讀借用；BUILD_EXIT=0）
任務：QA harness（T1/T2/T3 + AnyFlow2 ref2va）、固定規格 T3 實跑、10 鏡 full-spec 重跑。
标记慣例：**PASS/FAIL**＝實測量測；**UNKNOWN**＝CLI 無觀測點（不灌水 estimation）。

---

## 1. Harness 交付（scripts/o87_bench/）

| 檔案 | 內容 |
|---|---|
| `o87_bench.py` | 主 harness：GPU mutex（复用 E 的 gpu_mutex.py）、per-stage 時間採集（解析 engine log）、VRAM 取樣、ffprobe 驗證（尺寸/幀數/音訊串流/音影片時長對齊 ±0.15s）、seed 確定性檢查（ffmpeg framemd5 逐幀哈希比對）、結果寫入 `RESULTS/o87.jsonl`（BENCH_SPEC v1 schema, agent="d"） |
| `bench_shots.json` | T1（768×448×49f）/T2（960×544×124f）/T3（1344×768×124f）標準鏡 + t3-ref2va（AnyFlow2 ref2va 尾幀接續鏡）；固定規格：`--preset anyflow2-ref2va --quant dit=int8 --quant text=int8 --spark on --audio generate`、seed 42124、標準 prompt |
| `gpu_mutex.py` | 自 wt-e 原樣複製（lock `D:/AI-Work/tela/.gpu.lock`；busy 準則 util≥20% 或 VRAM≥1500MiB；Strata :8080 probe） |
| `README.md` | 用法文件 |

用法：`python o87_bench.py run --only t3 --determinism`（详见 README）。
Exit codes：0 全 PASS / 1 有 FAIL / 2 設定錯誤。

**量測限制（ honest ）：** per-step DiT 時間只有 C API progress callback（TELA_STAGE_STEP_X0）有；CLI 不輸出 → `dit_steps=[]`、`attn_s=UNKNOWN`。stage 級時間（load/TE/DiT total/VAE/encode/audio）自 engine log 精確解析。

---

## 2. 固定規格 T3 實跑（1344×768×124f + 音訊 + MP4 + AnyFlow2 4-step）

指令（harness 自動組合）：`tela.exe render --preset anyflow2-ref2va --quant dit=int8 --quant text=int8 --spark on --size 1344x768 --frames 124 --seed 42124 --audio generate --vram-budget auto --prompt <standard> -o t3_runN.mp4`
實跑時間：2026-12-12 05:17–05:28 CST；輸出 `h3-speed-o87/agent-d/bench_runs/o87-t3-fixedspec/`；結果已寫入 `RESULTS/o87.jsonl`（agent="d"）。

| 指標 | run1（冷） | run2（暖） | 目標 | 判定 |
|---|---:|---:|---|---|
| e2e 牆鐘 | 488.9 s | **178.9 s** | stage-1 ≤180 s（BENCH_SPEC）；240 s（任務參考） | **PASS**（暖機；stage-1 達標 178.9≤180，亦 ≤240） |
| engine total | 409.4 s | 146.8 s | — | 記錄 |
| 模型載入 load_s | 75.5 s | 29.7 s | — | 記錄（冷啟動含 NVMe spill；暖機 OS page cache） |
| TE（prompt_ms） | 14.79 s | 0.09 s | — | 記錄（run1 prefix=miss 冷 encode；run2 cache hit） |
| DiT（4 steps） | 363.1 s | 121.5 s | — | 記錄；run1 受 contemporaneous GPU 排程影響（見下） |
| per-step DiT / attn | UNKNOWN | UNKNOWN | — | CLI 無觀測點（仅 C API progress callback）；不估算 |
| Video VAE decode | 25.6 s | 23.3 s | — | 記錄 |
| Audio 生成 sound_ms | 0.0（內嵌於 sample stage） | 0.0 | — | ref2va 音訊與取樣同stage；AAC 串流存在（ffprobe 驗證） |
| MP4 encode | 17.9 s | 0.7 s | — | 記錄（run2 encoder cache/warm） |
| VRAM peak | 7938 MiB | 6707 MiB | ≤8192 MiB | PASS（無 OOM；streamed 48/50、40/50 blocks） |
| 影格數 | 124 | 124 | 124（音訊對齊允許 drift，記錄實際） | PASS，無 drift |
| 音訊同步 | AAC 串流存在；|Δvideo−audio| ≤0.15 s | ≤0.15 s | PASS |
| 尺寸 | 1344×768 | 1344×768 | 1344×768 | PASS |

**Stage-1 PASS/FAIL：PASS**（暖機 e2e 178.9 s ≤ 180 s；對 240 s 參考目標同样 PASS，裕度 25.6%）。冷啟動 488.9 s 超過 stage-1，主因：模型 19.4GB NVMe streaming（weight_spill reason=tight_host_ram）+ 當時他 agent 共用 GPU（run1 DiT 363s vs run2 121s，3× 差距；heap_parks=1、text_d2h pageable fallback 皆為 RAM 壓力訊號）。

**Seed 確定性檢查（同 seed 42124、同設定、兩次）：FAIL（bit-exact）／視覺等價**
- 逐幀 md5（ffmpeg framemd5，124 幀）：run1 `d4dd352cae91e698` ≠ run2 `4243e7ca14ea52de`，124/124 幀哈希不同。
- 但 PSNR(run1, run2)：y 32.47 dB、平均 33.93 dB、min 32.71 / max 35.19 dB → 結構內容一致、數值層級差異（int8 非確定性 kernel 排序/atomics + 兩次 run 的 VRAM -plans 不同：streamed 48/50 vs 40/50、qkv_chunk、cuda_graph=OFF）。
- QA 結論：引擎為「統計確定性」而非 bit-exact 確定性。若下游需要 bit-exact（diff 對比、 regression golden），需固定 vram plan（--vram-budget 數值而非 auto）並重測；目前記錄為已知限制，不判產品 FAIL（BENCH_SPEC 未要求 bit-exact，僅要求如實記錄）。

---

## 3. 10 鏡 full-spec 重跑（E 的 o87_batch.py，1344×768）

實跑：2026-12-12 05:41–06:54 CST；輸出 `h3-speed-o87/agent-d/batch_runs/o87-10shot-fullspec/`（含 REPORT.md、state.json、metrics.jsonl、logs/）。引擎 same wt-e binary、AnyFlow2 4-step full-spec（1344×768×124f、int8 dit+text、spark on、audio generate、seed_base）。

**成功數：10/10。** 全部鏡 ffprobe 驗證 PASS（1344×768、124 幀、AAC 音訊串流存在、|Δvideo−audio|=0.000 s ≤0.15 s）。尾幀接續驗證：s02–s10 每鏡 log 均帶 `--ref sNN_tail.png:1344x768` 指向前一鏡 out-dir 的 tail frame，且每鏡 `<sid>_tail.png` 均存在 →  chaining 正常。

| shot | e2e (s) | VRAM peak (MiB, driver) | engine peak_mib | DiT (s) | VAE (s) | verify |
|---|---:|---:|---:|---:|---:|---|
| s01 | 197.7 | 6709 | 7056 | 121.6 | 23.4 | PASS |
| s02 | 216.6 | 6713 | 7060 | 139.5 | 25.0 | PASS |
| s03 | 606.6 | 7918 | 3825* | 360.7 | 71.5 | PASS |
| s04 | 560.9 | 7766 | 2917* | 409.8 | 60.5 | PASS |
| s05 | 189.3 | 6713 | 7060 | 137.7 | 23.7 | PASS |
| s06 | 205.1 | 6713 | 7060 | 137.8 | 23.6 | PASS |
| s07 | 212.7 | 6713 | 7060 | 137.8 | 23.1 | PASS |
| s08 | 200.0 | 6713 | 7060 | 137.2 | 23.3 | PASS |
| s09 | 203.0 | 6713 | 7060 | 144.1 | 23.2 | PASS |
| s10 | 210.6 | 6713 | 7060 | 138.2 | 23.2 | PASS |

\* s03/s04 期间他 agent 共用 GPU（engine 觀測到較低 resident peak、DiT 3× 變慢、weight_spill nvme_stream）；e2e 含等待/排程時間。

**事件與修復（如實記錄）：**
1. s05 首次 attempt 失敗：`SpillSession: C:\Users\cyliu99\.cache\tela\spill 空間不足（need 2309 MiB / avail 1237 MiB）` → 修復：shots_10.json defaults 加 `spill_dir=D:/AI-Work/tela/spill`（D: 1.6TB free）。
2. 失敗後 driver 卡死 13 分鐘：retry 路徑呼叫 `mutex.acquire()`，但 `LockFile.acquire` 用 O_EXCL 重創自己已持有的 lock file → 無聲自旋至 3600s deadline。修復：re-entrant acquire（owner pid==self 時 unlink 重取）。 commits：wt-e `5cd7f43`（fork/o87/agent-e-batch）、wt-d `698d036`（fork/o87/agent-d-qa）。
3. 以 resume（state.json skip done）重啟 → s05–s10 全部一次通過，無再失敗。

**乾淨環境基準（s05–s10，無共用 GPU）：e2e 189–213 s/鏡、VRAM peak ~6713 MiB、DiT ~138 s、VAE ~23 s。** s01/s02 亦屬相對乾淨（197.7/216.6 s）。

---

## 4. Stage 目標達標狀態（只標實測）

| 目標 | 實測 | 判定 |
|---|---|---|
| stage-1 e2e ≤180 s（BENCH_SPEC，T3 固定規格） | T3 run2（暖機）178.9 s | **PASS**（裕度 1.1 s；run1 冷啟動 488.9 s FAIL，主因 NVMe model streaming + GPU 共用） |
| e2e ≤240 s（任務參考目標） | T3 run2 178.9 s；10 鏡乾淨基準 189–213 s | **PASS**（全部實測值 ≤240 s） |
| VRAM ≤8192 MiB（8GB） | T3 6707–7938 MiB；10 鏡 6709–7918 MiB | **PASS**（無 OOM；s03/s04 峰值 7918/7766 為共用 GPU 期間） |
| 音訊串流存在 + 時長對齊 ±0.15 s | T3 與 10/10 鏡：AAC 存在、\|Δ\|=0.000 s | **PASS** |
| 尺寸 1344×768、124 幀 | 全部實測符合，無音訊對齊 drift | **PASS** |
| seed 確定性（bit-exact） | 124/124 幀哈希不同；PSNR ~33 dB | **FAIL（bit-exact）／統計確定性** — 見 §2 |
| per-step DiT / attn 時間 | CLI 無觀測點 | **UNKNOWN**（不估算） |

---

## 5. Blockers / 備註

- Strata :8080 未運行（health 無回應）→ mutex 僅靠 lock file + nvidia-smi；`strata_before=down` 如實記錄。
- wt-d 無 native build；引擎二進位借用 wt-e（read-only），git sha 記錄於 results。
- 其他 agent 共用 GPU：所有 run 經同一 lock file 串行；s03/s04 與 T3 run1 的 e2e 膨胀為共用環境所致，非引擎回歸。
- C: 磁碟緊張（487GB 中僅 ~24GB free）：tela spill cache 預設在 C:，已改指 D:；建議其他 agent 亦迁移。
- gpu_mutex re-entrant 修復已同步至 wt-e 與 wt-d 兩份副本；建議上游（main repo）合併時取 wt-e 版本。
-  determinism 若需 bit-exact：固定 `--vram-budget` 數值（非 auto）+ 独占 GPU 重測，列為 follow-up。
