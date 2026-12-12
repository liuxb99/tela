# O87 Serve Live — Agent G HTTP API 實測報告

日期：2026-12-12（台北）．實測者：Agent G（o87/agent-g-verify）
目的：在 O87 上實測 `tela serve` HTTP API（wt-b 二進位），並複測 determinism、驗證 Strata/GPU 互斥。

## 0. 環境

| 項目 | 值 |
|---|---|
| 二進位 | `D:/AI-Work/tela-wt-b/native/build/sm89/tela.exe`（wt-b，含 qkv-chunk policy，唯讀借用） |
| 啟動指令 | `tela.exe serve --port 18765 --preset anyflow2-ref2va.txt`（TELA_MODELS=D:/AI-Work/tela/models） |
| 啟動耗時 | ~37 s（冷啟動含模型載入）；常驻 VRAM ~6.2 GB |
| GPU | RTX 4060 Laptop 8 GB（SM89） |
| 測試腳本 | `serve_api_tests.py`、`multipart_retest.py`、`mutex_verify.py`（存於 `D:/AI-Work/h3-speed-o87/agent-g/`，隨 commit 收錄於 `scripts/o87_agent_g/`） |
| 原始結果 | `serve_api_results.json`（20 筆）、`mutex_verification.json`（9 筆） |

**注意**：default preset 啟動會失敗（缺 lora `pika_h3_flex_ref2va_v1_bf16`，models/loras/ 不存在）；
`anyflow2-ref2va.txt` preset 自包含可用模型，為本輪實測所用。

## 1. Endpoint 實測結果（port 18765）

| Endpoint | Method | HTTP | 實測摘要 |
|---|---|---|---|
| `/livez` | GET | 200 | `{"alive": true, "status": "ok"}`（20 ms） |
| `/readyz` | GET | 200 | `{"ready": true, "status": "ok"}`（26 ms） |
| `/health` | GET | 200 | `abi_version=5, gpu="RTX 4060 Laptop GPU", ok=true, ready=true, renders=1`；含 `residency`（aux_tier=disk、aux_evictions）、`vram_free_mb` 等欄位（4 ms） |
| `/metrics` | GET | 200 | Prometheus 格式：`tela_ready`、`tela_jobs_queued`、`tela_jobs_active`、`tela_requests_total`、`tela_renders_total`（12 ms） |
| `/v1/models` | GET | 200 | 列出 `Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors`（20.97 GB，INT8，capabilities: video/image/audio/controlnet，default_fps=24） |
| `/v1/videos` | GET | 200 | 列出歷史 job（含 completed job 的 elapsed_s、expires_at 等欄位） |
| `/v1/videos` | POST | **202** | 提交 480×256×33f+audio（seed 42124）→ 回 `id=vid_00000038_41d4f430, status=queued, progress=0` |
| `/v1/videos/{id}` | GET | 200 | poll 9 次取樣：`in_progress` 15→18→31→48→63→81→95→**completed 100**；elapsed 21.5 s（暖機後）；輸出幀數回報 39（請求 33；VAE temporal chunk 決定輸出具幀數） |
| `/v1/videos/{id}/content` | GET | 200 | `video/mp4`，562,770 bytes，下載耗時 <1 s |
| `/v1/videos` | POST (multipart) | 400 | `options[]=preset=anyflow2-ref2va` 被拒：`"option 'preset' is not allowed over HTTP"`（見 §3 gotcha #1） |
| `/v1/videos` | POST (multipart) | **202** | ref chaining：job1 尾幀 `input_reference=@tail.png` → 新 job（seed 42125）→ completed（elapsed 35.2 s）→ content 349,162 bytes |
| `/v1/videos` | POST | 202 | cancel 測試 job（65f）提交成功 |
| `/v1/videos/{id}` | DELETE | **200** | `{"deleted": true, "object": "video.deleted"}` — queued job 取消成功 |
| `/v1/videos/{id}` | GET（cancel 後） | **404** | `{"error": {"code": "not_found", ...}}` — 已取消 job 自列表消失 |
| `/v1/videos/{id}/events` | GET (SSE) | 200 | `text/event-stream`：20 s 內收到 8 筆 `event: progress`（含完整 job JSON）— SSE 可行 |
| `/free` | POST | 200 | `{"ok": true, "vram_free_mb": 7094, "vram_total_mb": 8187}` — VRAM park 生效（free 1093→7094 MB） |
| `/health`（post-free） | GET | 200 | `vram_free_mb=7094` 反映 park 狀態 |

實測請求/回應完整原文見 `scripts/o87_agent_g/serve_api_results.json`（20 筆，含時間戳）。

## 2. 效能 observes

- 480×256×33f+audio：冷啟動後首個 job 52.9 s；暖機後 21.5 s（DiT ~34 s 為首 job；暖機後大幅縮短）。
- multipart ref-chaining job（含 ref 解析）：35.2 s。
- 33f 請求 → 輸出 39 幀（job 物件 `frames` 欄位）：輸出具幀數由 VAE temporal chunk 決定
  （`vae::Decoder::output_frames(latent_t)`，video_vae.cpp:992），非請求幀數；下游取尾幀/對時需留意。

## 3. HTTP gotchas（實測確認＋新發現）

1. **【新】`options[]=preset=...` 過 HTTP 被拒**：wt-b 的 HTTP option whitelist 不含 `preset`
   （`render_spec.cpp:707` `"option 'preset' is not allowed over HTTP"`）。
   `O87_SERVE_API.md` 第 83 行的範例 `-F "options[]=preset=anyflow2-ref2va"` 對 wt-b 已過時 —
   preset 改由 serve 啟動時 `--preset` 指定（server-side）。**建議修文件**。
2. `Content-Length` 必填（除 `/free`）— 與既有文件一致；multipart 手動組包時 boundary/Content-Type 需正確。
3. cancel（DELETE）後 job 直接 404（非 `cancelled` 狀態保留）— 文件未載明，實測確認。
4. `@file` prompt 展開為 CLI-only — 與既有文件一致。
5. POST 回 202（非 200/201）；job 列表有 `expires_at`（結果保留期）。

## 4. Determinism 複測（固定 vram-budget + 獨佔 GPU）

背景：Agent D 於 1344×768×124f、`--vram-budget auto` 下 bit-exact FAIL（124/124 幀哈希不同，PSNR ~33 dB），
根因＝int8 非確定性 kernel ＋ 兩次 run VRAM plan 不同（streamed 48/50 vs 40/50）＋ GPU 共用。
Follow-up：固定 `--vram-budget` 數值＋獨佔 GPU 重測。

本輪設定（`determinism_test.py`）：

```
tela.exe render --preset anyflow2-ref2va --quant dit=int8 --quant text=int8 --spark on
  --size 480x256 --frames 33 --seed 42124 --audio generate
  --vram-budget 5gb --prompt "A red fox trots through a forest clearing, golden morning light"
  （同 seed 同設定跑兩次；ffmpeg framemd5 逐幀哈希比對；FAIL 時加測 PSNR）
```

獨佔方式：`gpu_mutex.py` lock 由 live holder process（`lock_holder.py`）持有，避免 CLI lock 的 dead-pid stale 問題；
空窗＝Agent F 40 鏡 stress batch 結束（BATCH_EXIT=0，GPU 0 MiB）後 holder 於 09:53:19 取得 lock，兩個 run 期間全程持有。

**結果：PASS — bit-exact ✅**

| 項目 | run1 | run2 |
|---|---|---|
| rc / e2e | 0 / 64.0 s | 0 / 48.3 s |
| 影格數（framemd5） | 39 | 39 |
| 逐幀哈希 | 39/39 | 39/39 — **全部相同** |
| overall md5 | `19a3961abf69eb2a882fcae9108c813c` | `19a3961abf69eb2a882fcae9108c813c` |
| mp4 檔案 md5 | `38cf149d30b8d71b9ba4c90c73cf3d72` | `38cf149d30b8d71b9ba4c90c73cf3d72` — **位元組級相同** |

結論：**固定 `--vram-budget 5gb` ＋ 獨佔 GPU ⇒ 同 seed 同設定 bit-exact**（甚至輸出 mp4 位元組級相同，強於逐幀哈希比對）。
Agent D FAIL 的三個根因中，「auto budget 導致兩次 run VRAM plan 不同」與「GPU 共用」被本設定消除；
此 size/budget 下未觀察到 int8 非確定性 kernel 的位元差異。記錄為**已知可行設定**：
`480×256×33f + --vram-budget 5gb + 獨佔 GPU + 同 seed` → bit-exact。
（D 的 1344×768×124f 大尺寸是否仍受 int8 kernel 影響，需另行以大尺寸＋固定 budget＋獨佔重測。）

備註：
- 第一次嘗試（09:49）因 F 的 s40 仍在渲染、preflight OOM（1.3 GiB free）失敗；F batch 結束後的第二次嘗試為有效結果。
- 測試腳本 bug 修正：ffmpeg framemd5 資料行為 6 欄（stream#,dts,pts,dur,size,hash），原腳本要求 ≥7 欄導致 0 幀；已修（`determinism_test.py`）。
- 完整結果：`scripts/o87_agent_g/determinism_results.json`。

## 5. Strata / GPU 互斥驗證

### 5.1 Strata 狀態

- `strata-poly.exe`（D:/AI-llama-cpp/PolyStrata/）**無 HTTP serve 模式**（help 無 --serve/--port；為批次工具）。
- 官方 desktop 驗證包 preflight：`host/server/index.mjs`（port 47831，`shell-prefs.mjs DEFAULT_PORT`）。
- 本轮以 **Python mock Strata server** 替代：`python -m serve.server --engine mock --port 8080`
  （`D:/AI-llama-cpp/PolyStrata/source/terminal/serve/`）— `/health` 回 `{"status":"ok","model":"qwen3.8-flash-next",...}`，
  `/status` 回 `{"busy":false,"queued":0}`。gpu_mutex 的 strata probe 讀 `/health`（busy 欄位在 `/status`）。
- O87_PRODUCTION.md 的 `strata_urls: http://127.0.0.1:8080/health` 與此相容。

### 5.2 gpu_mutex 驗證（`mutex_verify.py`，9/9 PASS）

| 檢查 | 結果 | 細節 |
|---|---|---|
| A strata-live-probe | PASS | `/health` 200；無 busy 欄位（busy 在 `/status`） |
| B1 strata-busy-detected | PASS | busy=true → strata_busy=True |
| B2 acquire-blocked-while-busy | PASS | Strata busy 時 acquire(4s) 回 False |
| B3 acquire-succeeds-when-idle | PASS | busy→idle 後 0.1 s 內 acquire 成功 |
| C1 lock-blocks-second-acquirer | PASS | holder 存活時第二個 acquire 被擋 |
| C2 lock-owner-visible | PASS | lock 檔 owner pid＝holder 實際 pid（注意：Windows venv launcher 使 `Popen.pid ≠ child pid`，holder 需自報 pid） |
| C3 dead-pid-lock-broken | PASS | holder 退出（dead pid）後 lock 被視同 stale 並打破 |
| D stale-by-age-broken | PASS | 超過 stale_lock_s 的 lock 被打破 |
| E nvidia-smi-gating | PASS | vram_used 6267 MB ≥ 1500 threshold → gpu_busy=True |

### 5.3 實機互斥互動（真實觀測，非模擬）

- Agent F 的 40 鏡 batch（`o87_batch.py`，batch-mode）在 serve 常驻期間（VRAM 6.2 GB ≥ 1500 threshold）
  正確觀測 `gpu_busy=True` 並等待 — **nvidia-smi 訊號擋住 tela render 的真實案例**。
- 本 agent 以 CLI `gpu_mutex.py lock` 取得 lock 後 exited → owner pid 死亡 → F 的 batch 將其視為 stale 並打破
  （`breaking stale lock: pid 37800`）— **確認 lock 持有意義需要 live process**（CLI lock 动作的已知限制）。
- 教訓已套用：本輪 determinism 獨佔改用 live holder process（`lock_holder.py`），acquire 後常驻直到釋放。

## 6. 重現方式

```bash
# serve（wt-b 二進位）
TELA_MODELS=D:/AI-Work/tela/models D:/AI-Work/tela-wt-b/native/build/sm89/tela.exe \
  serve --port 18765 --preset anyflow2-ref2va.txt

# API 測試（需 serve 運行中）
python scripts/o87_agent_g/serve_api_tests.py        # 全 endpoint
python scripts/o87_agent_g/multipart_retest.py       # multipart ref chaining 單測

# 互斥驗證
python scripts/o87_agent_g/mutex_verify.py

# determinism（需獨佔 GPU：先 gpu_mutex.py lock 或等待 F batch 結束）
python scripts/o87_agent_g/determinism_test.py
```

## 7. 結論摘要

- HTTP API 全 endpoint 實測通過（含 SSE、cancel、multipart ref chaining、/free）。
- 文件發現：`options[]=preset=` 範例對 wt-b 過時（§3.1）；cancel 後 404 行為未載明（§3.3）。
- gpu_mutex 9/9 PASS＋實機觀測確認 nvidia-smi gating 與 stale-lock 行為；CLI lock 需 live holder 的教訓已記錄。
- Determinism：見 §4（獨佔空窗結果）。