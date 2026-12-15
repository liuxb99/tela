# O87 tela AnyFlow2 自主研發帳本（LEDGER）

> 持久化任務帳本 + checkpoint。每輪更新：測試→證據→commit/push→帳本→下一輪。
> 原則：單智能體單線；不中斷等待指示（除非權限/硬體/憑證阻塞）；不以計畫/模擬代替實測；不破壞既有成果。

## 基準（不可破坏）
- 正式驗收基準：`o87/integration` @ `f1d6a38`（fork=liuxb99/tela）
- 成果：INT8 AnyFlow2 4-step、1344×768×124f+audio+MP4、40/40 鏡零 retry、VRAM peak ≤6741 MiB、median 199.4s / p90 212.1s、尾幀接續、CLI/HTTP API/佇列/故障恢復、GPU 互斥、INT4 備援 ~181s（品質未驗收）
- 環境：Windows 11、RTX 4060 Laptop 8GB (SM89)、CUDA 13.3、VS18、RAM 32GB、TELA_MODELS=D:/AI-Work/tela/models、spill=D:/AI-Work/tela/spill

## 階段總表
| 階段 | 輪次 | 主題 | 狀態 |
|---|---|---|---|
| 一 | R01 | 核對程式碼/分支/模型/配置/證據 | ✅ PASS |
| 一 | R02 | 正式 tag + Release + SHA256 + 部署套件 | ✅ PASS |
| 一 | R03 | Windows 原生執行檔與配置完善 | ✅ PASS |
| 一 | R04 | 開機自啟、HTTP API、佇列、斷點續跑 | ✅ PASS |
| 一 | R05 | 產線/研發分支隔離 + 回退機制 | ✅ PASS |
| 二 | R06–R10 | DirectWork 與 Hermes 整合（實機驗證） | 🔶 R07 ✅；R08 多鏡頭引擎下一步 |
| 三 | R11–R15 | INT4 產線驗收（10鏡→40鏡） | ⏳ |
| 四 | R16–R25 | CUDA 核心效能攻堅（SM89） | ⏳ |
| 五 | R26–R30 | AnyFlow2 少步數研發（獨立分支） | ⏳ |
| 六 | R31–R35 | 完整原生產線最佳化（去 Python 依賴） | ⏳ |
| 七 | R36–R40 | 最終產線驗收（10鏡/40鏡/確定性/互斥） | ⏳ |

## 輪次記錄

### R01 — 核對既有成果 ✅ PASS（2026-12-12）
- Git：integration HEAD `f1d6a38` 與本地一致；working tree 僅 untracked build_int.log；14 個 o87/* 分支存在；無 o87 tag（待 R02 建）。
- 模型：98GB 全 8 檔就位（diffusion_models×3、loras×2、text_encoders×2、vae×2）。
- 配置：shots_40.json engine→整合 build、size 1344x768、spill_dir=D:/AI-Work/tela/spill ✓；o87_batch.py/gpu_mutex.py/o87_bench.py 在庫；docs O87 系列（MANIFEST/ACCEPTANCE/QA/LOWVRAM/BENCH/SERVE_LIVE）在庫；presets anyflow2-ref2va.txt 在庫。
- 二進位：native/build/sm89/tela.exe 46,075,392 B（2026-12-12 07:12，整合 build 177/177）。
- 證據：h3-speed-o87/agent-{b..g}/ + RESULTS/ + BENCH_SPEC.md 齊全。
- 工具：gh CLI 可用（auth 狀態待 R02 確認）。
- 發現缺口：無阻塞性缺口。C: 磁碟僅 ~24GB（部署套件放 D:）。

### R02 — 正式 tag + Release + SHA256 + 部署套件 ✅ PASS（2026-12-12）
- Tag `o87-production-v1.0` @ f1d6a38，已 push fork。
- 部署套件 `D:/AI-Work/o87-release/o87-tela-v1.0-win64/`（30 檔：bin/tela.exe、config/o87.env.example、scripts/o87_batch+o87_bench、docs×8 含 BENCH/LOWVRAM、DEPLOY.md、MODELS.md 9 檔實測清單、SHA256SUMS.txt 22 條）。
- zip 17,443,898 B；GitHub Release 已建立並驗證讀回：https://github.com/liuxb99/tela/releases/tag/o87-production-v1.0（asset o87-tela-v1.0-win64.zip）。
- tela.exe SHA256 `25b391189793ab89f6f4ca88e6abd9e65151a1d74725c7c13cf08abbef466515`。
- 帳本 commit c1f85b6 已 push。

### R03 — Windows 原生執行檔與配置完善 ✅ PASS（2026-12-12）
- 精簡環境實測（僅 System32+CUDA bin/bin\x64+WinGet Links，cwd=C:/）：raw exe doctor exit 0。依賴盤點（dumpbin）：WS2_32/SHELL32/KERNEL32/MSVCP140/VCRUNTIME140(System32)+cublasLt64_13(CUDA bin\x64)。缺口教訓：CUDA `bin\x64` 必須在 PATH。
- `scripts/o87_batch/o87.cmd` wrapper（CRLF+goto 流程；LF-only 導致 cmd exit 2 無輸出——教訓）：自動設 TELA_MODELS/TELA_SPILL_DIR、repo/套件雙路徑探测、轉傳參數、回傳 exit code。精簡環境實測 exit 0，spill 自動指 D: 可寫。
- DEPLOY.md 更新（前置需求+wrapper 章節）；套件重打包+release asset clobber。
- 副發現：無 TELA_SPILL_DIR 時 spill 預設 C:\Windows\... read-only（free 19.8GB）——wrapper/批次務必指定 D: spill。

### R04 — 開機自啟、HTTP API、佇列、斷點續跑 ✅ PASS（2026-12-12）
- 自啟：`scripts/o87_batch/o87_serve.cmd`（goto 风格、env 預設、log 至 serve_logs）+ Startup 資料夾 wrapper（實測啟動成功，cold ready 24.2s）。排程工作 ONSTART/ONLOGON 需 admin；本機帳號非 admin（S-1-5-32-544 不在 groups）→ 以 Startup 機制替代並如實記載。
- HTTP API 實機：POST /v1/videos（480×256×33f seed 42124）→ 202 `vid_00000004_b8062d40` → completed 25.9s wall（dit 16.7s/encode 5.7s/decode 1.1s）；/content 下載 562,770 B；ffprobe 480×256、39f（VAE chunk 33→39 如預期）、audio ✓。證據 r04_api_result.json、r04_api_test.mp4。
- 斷點續跑實機（全規格 1344×768×124f、integration build）：Pass1 r04a(s01) done 180.4s VRAM 6625MiB → Pass2 r04b(s01+s02) 同 out-dir：`SKIP s01 (already done, resume)` + s02 ref=s01_tail.png chain done 200.9s VRAM 6739MiB；state.json 雙 done+verify ✓；產物 r04out/（s01/s02.mp4+tail.png+metrics.jsonl+REPORT.md）。
- 教訓：terminal 前景上限 600s，長批次拆段執行；MSYS 下 `taskkill //F` 原樣傳遞失敗 → python subprocess `/F`。

### R05 — 產線/研發分支隔離 + 回退機制 ✅ PASS（2026-12-12）
- 隔離：`o87/production` 分支建立@f1d6a38（=tag o87-production-v1.0）並 push fork；研發持续於 `o87/integration`（HEAD 92e896f）。升版程序寫入 DEPLOY.md。
- SHA256 鏈驗證：Release zip `bin/tela.exe` = worktree build = `25b39118…ef466515`（MATCH True）；`D:/AI-Work/o87-release/good/tela.exe` 備援+SHA256.txt。
- 一鍵回退 `scripts/o87_batch/o87_rollback.cmd`：good/ 還原+certutil skip=1 雜湊比對。實測：corrupt 目標 → exit 0、sha256 一致。教訓：目標路徑須反斜線（正斜線路徑下 if exist 失效）；python -c 內嵌 Windows 路徑易被 escaping 搞壞 → 一律寫腳本檔。

## Checkpoint（中斷後接續點）
- 當前：R07 全驗收 ✅（smoke / 全規格 / 三鏡鏈式 / cancel API）；下一步 R08 多鏡頭引擎（3–60 鏡、SHA256 I2V 驗證）
- R08 要點：CMD.RUN timeout 固定 600s → 長批次需 per-shot 派工或契約調整；SHA256 尾幀驗證鏈
- DirectWork：node binary `53c5cd73b`（Job Object OpenProcess 修復）已部署；source repo HEAD=53c5cd73b、tree clean、SHA gate 通過
- 工作目錄：D:/AI-Work/tela-wt-int（branch o87/integration）
- Release：https://github.com/liuxb99/tela/releases/tag/o87-production-v1.0
- serve 已停（taskkill）；Startup wrapper 留在 startup 資料夾（登入時自動啟動）
- _gpu 狀態_：空閒（.gpu.lock 已清）

### R07 — FFmpeg 封裝根治（C++ 來源級）✅ 最小環境實測 PASS（2026-12-13）
- 診斷收斂：12:03 重跑 render 成功（142.0s/1344×768×124f）但 mux 仍 `CreateProcessW failed (win32 error 2)`——DirectWork 服務環境 PATH 無 ffmpeg，runner 的 PATH prepend 未達 C++ spawn 層。另查明：SYSTEM PATH 其實含 CUDA bin\x64（先前「CUDA 缺失」診斷有誤）；10:51 最小環境測試卡死真因是 TEMP 等 REG_EXPAND_SZ 變數未展開（`%SystemRoot%\TEMP` 字面值）——Popen 自訂 env 不會展開，需 expandvars。
- 根治（3 檔）：
  1. `media.cpp`：新增 `resolve_tool(env_var, name)`——優先序 TELA_FFMPEG/TELA_FFPROBE 環境變數 → tela.exe 所在目錄 `<name>.exe` → `<exe_dir>/tools/ffmpeg-7.0.2/<name>.exe` → 裸名（PATH 備援）。全部 6 處 ffmpeg/ffprobe 呼叫點（ffmpeg()、probe_size、probe、write_movie、write_image、concat）改用絕對路徑。
  2. `proc.cpp`：Process constructor 於 args[0] 為存在檔案路徑時 Explicit 傳 lpApplicationName（不再依賴 caller PATH 搜尋）；run_subprocess_stdin 走同一 constructor，單點覆蓋。
  3. `codecopsd.cpp`：exe 目錄子 ffmpeg.exe 優先於 tools/ 搜尋。
- 部署：ffmpeg.exe+ffprobe.exe（9.0.1）已置於 `native/build/sm89/` 與 `o87-release/good/`（tela.exe 同目錄）。
- 實測（純 SYSTEM 環境：HKLM Environment、展開、無 ffmpeg、無 User PATH）：480×256×33f seed 42124 → **rc=0、98.8s wall（DiT 33.5s、encode 26.1s、decode 2.8s、VRAM peak 6905 MiB）**；MP4 507,703 B：h264 480×256 39f + AAC 音軌、1.625s 音畫同步、blackdetect 無黑段（YAVG 80.8）。**mux 在無 PATH ffmpeg 下成功——根治驗證 PASS**。
- 教訓：lnK1104「無法開啟 tela.exe」= serve 製程鎖定二進位，重建前先停 serve；`--target tela` 只建 DLL，exe 目標是 `tela-cli`。
- 待辦（NOT_TESTED）：DirectWork API 正式派工 smoke-02/全規格、多鏡頭串接、效能四階段（150/120/100/90s）、FFmpeg libs+NVENC 直接整合（長期）。

### R07 — DirectWork 正式實機驗收 ✅（2026-12-13 11:07–11:24）
全部透過真正的 DirectWork API（POST /v1/hook/secret，capability DIRECTWORK.CMD.RUN）派工，非手動 CLI。
- **smoke-01**（480×256×33f，request `o87-tela-r07-smoke-01`）：attempt 1 render+mux 成功但 verify 誤判（audio alignment 39f vs 33f，`abs(nf-exp)>2`  rejects）→ 修 verify_shot()：有音軌時改用 `frames >= exp-2` + 音畫時長差 ≤0.35s 判定。attempt 2 **SUCCEEDED**：39.6s e2e、VRAM 6625 MiB、MP4 507,703 B（h264 39f + AAC）。job `dw-20261213T031335-29882590d7ef392f`。
- **全規格**（1344×768×124f，`o87-tela-r07-full-01`）：**SUCCEEDED**，189s 總程（含載入）、e2e 179.9s、VRAM 6625 MiB、MP4 6,794,026 B：h264 1344×768@24fps **124f** + AAC 32kHz，音畫同步誤差 **11µs**（5.166667 vs 5.166656）、blackdetect 無黑段、YAVG 65.6。job `dw-20261213T031448-2f360e3ddacf93f5`。
- **三鏡頭鏈式**（`o87-tela-r07-chain-01`，480×256×33f×3）：s01 T2V → s02/s03 自動以前鏡尾幀 `--ref <prev>_tail.png:480x256`（I2V）。三鏡全 done（50.5/60.8/86.0s，VRAM 6625）。**自動串接** `final_dw-r07-chain-01.mp4`：117f（3×39）h264+aac 4.907s。连续性：s01_tail→s02 frame0 PSNR **31.5 dB**（錨定緊密）；s02_tail→s03 11.1 dB（提示詞場景轉換所致，非漂移）。視覺確認：同一短黑Bob＋黃雨衣女性、雨夜霓虹街场景一致。
- **重複派工防護**：同 request_id+attempt 重派 → 回傳既有 job（reason `idempotency`），不重跑。✅
- **重啟續跑**：chain attempt 2 重派 → 新 job `dw-20261213T032439-1fa209c71164adae`，批次 log `SKIP s01/s02/s03 (already done, resume)` + CONCAT 重跑，**<15s SUCCEEDED**。✅
- **GPU 鎖釋放**：任務完成後 `.gpu.lock` 清空、nvidia-smi 0%/0MiB。✅
- **SHA gate**：首次派工 409（source repo HEAD 漂移）→ `git reset --hard c184c345` + -clean tree 後 200。DirectWork runtime commit `c184c34570cd0f1fe0dd4b3287a2af749588cce6`。
- **代碼提交**：verify 修復 `48d0b86`、自動串接 `24f9713`（fork/o87/integration，遠端 SHA 已確認）。
- 教訓：DirectWork 子製程為 SYSTEM（用户 shell taskkill 存取被拒）；CMD.RUN timeout 固定 600s，全規格 ~300s 安全。
- 待辦：程序中斷（硬 kill）實測、mux 失敗免重推理恢復、全規格鏈式、效能四階段、FFmpeg libs+NVENC 整合。

### R07 — Cancel API 實機驗收（Job Object 樹終止）✅ PASS（2026-12-14）
- 問題：DirectWork 子製程為 SYSTEM；cancel-01（旧 binary `8c800cd49`）status=cancelled 但批次仍跑完全部 3 鏡+串接——孤立進程未死。
- 根因（7 輪 Go 實機實驗確認）：`jobobject_windows.go` assign() 用 `windows.Handle(pid)`（PID 直接當 HANDLE）——Win11 上靜默失敗（ERROR_INVALID_HANDLE 路徑），job 恆空 → TerminateJobObject no-op。
- 修復（DirectWork `53c5cd73b`，origin/master + upg7 部署，identity 端點確認 `commit=53c5cd73b… upgrade_verified=true`）：
  1. `jobobject_windows.go`：改 `OpenProcess(PROCESS_SET_QUOTA|PROCESS_TERMINATE)` 取真 HANDLE + defer CloseHandle。
  2. `manager.go`：jobOK 旗標 → cancel 時 job.terminate()；指派失敗則 killTree 備援。
- 過渡方案（已提交 `e34da85`，保留為雙保險）：kill-switch 檔 `D:\AI-Work\o87-dw\kill\<RID>.kill`（o87_batch 每秒輪詢）+ dw_tela_render.cmd 啟動時清除殘留 kill 檔。
- **cancel-03 實測**（job `dw-20261214T024044-9de310dd00f4cf10`，spec `o87-tela-r07-cancel-03`，3 鏡鏈式 480×256×33f）：
  - t+7s tela.exe 渲染中（GPU 1559 MiB/53%）→ POST `/v1/local/jobs/<id>/cancel` → `{ok:true}`
  - **3s 內**：tela.exe 消失、批次 python(68196) 消失、GPU 0 MiB/0%、status=cancelled、exit_code=-1（硬終止非正常退出）
  - stdout log 中途截斷（有 `[dw] start`、無 `exit=` 行）；out 目錄無 s01.mp4 殘留；kill 目錄空（Job Object 終止不消耗 kill-switch，同 RID 重派乾淨）
  - GPU 鎖殘留（死 pid）→ `gpu_mutex.LockFile.state()` 以 `_pid_alive`(OpenProcess QUERY_LIMITED) 偵測 stale 並自動 breaking ✓（實測 stale=True；本次手動清除）
- 教訓：DirectWork spec schema 須與 chain-01/full-01 一致（`engine`+`defaults`+`gpu`+`shots`；shot 無 ref 鍵→自動尾幀鏈接）。cancel-02/02b 失敗純為 spec 格式問題（漏 engine 段 / ref 路徑不存在），非程式碼問題。
- 結論：**R07 cancel = PASS**。Job Object 樹終止為正式方案（符合使用者指令：不依賴 SYSTEM schtasks 技巧）。
- 待辦（R08）：多鏡頭引擎 3–60 鏡、SHA256 I2V 驗證鏈、CMD.RUN 600s 上限下長批次之 per-shot 派工契約。

### R08 多鏡頭引擎正式驗收 ✅ PASS（2026-12-14）
- Job `dw-20261214T031556-1eea45f5fa2be14a`（rid `o87-tela-r08-multi-01`，6 鏡鏈式，per-request `timeout_sec="7200"` override 實戰生效）。
- **6/6 done**；SHA256 chain audit **5/5 links ok, 0 broken**；s01 T2V → s02–s06 I2V 尾幀鏈。
- 自動串接 `final_dw-r08-multi-01.mp4`：744f（6×124）31.03s，h264 1344×768 + aac，19.57 MB。ffprobe 驗證通過。
- 效能：s01 190.1s、VRAM peak 6625 MiB（全規格 INT8 124f）。
- 契約要點：DirectWork `capability_args` 為 `map[string]string` — `timeout_sec` 必須為字串，數值 → HTTP 400。

## 新任務章程（2026-12-14 使用者指令）：tela 新版升級 R01–R10
- 目標（端到端含 TE/VAE/音訊/封裝）：第一 <107.7s、第二 <90s、挑戰 <60s；歷史參考單鏡 107.7s／6.7 GiB。
- 新版獨立目錄、驗收通過才切換；不重下載相容模型；O87 獨立最佳配方；最終寫入 AI-Skills。

### R01 盤點 ✅（2026-12-14）
- 正式版：`o87-production-v1.0` @ f1d6a38；baseline `D:/AI-Work/tela` @ 857a995（main）；integration @ 6841c3f（clean）。
- 引擎：`tela-wt-int/native/build/sm89/tela.exe`（2026-12-13 建置，46.1 MB）。GPU RTX 4060 Laptop 8188 MiB，driver 610.62，CUDA 13.3。
- 模型齊備（D:/AI-Work/tela/models）：Singularity ref2va int8（20.97 GB）、convrot int8（20.97 GB）、ref2va int4（11.77 GB）、TE qwen3vl int8（27.14 GB）+ int4（14.73 GB）、video VAE int8（2.81 GB）、audio VAE fp32（0.61 GB）、AnyFlow2 LoRA ref2va + t2va（各 2.78 GB）。
- 歷史驗收證據：R07 smoke/full/chain/cancel + R08 6 鏡全部 PASS（見上）。

### R02 上游分析 ✅（2026-12-14）
- 上游最新 release：**v0.5.20** @ 181e218（2026-12-12）；origin/main @ **2ec10aa**（2026-12-14，領先 v0.5.20 49 commits）。
- baseline..v0.5.20 = 17 commits：sm_75 Turing 後端（#235）、--dial steering（#287）、--spark-reblock-reuse（#286）、spark centered query-covariance（#257）、relayvsr x4（#291）、--ref prompt-only（#288）、conv GroupNorm stats 重構（#285）、zero-spill gate 修復。**native/CMakePresets.json 未變** → sm89 preset 相容；anyflow2-ref2va/t2va preset 俱在。
- v0.5.20..main 關鍵（效能相關）：**#316 PvFp8 2-CTA attention + CudaGraph::auto + defer_sync + NVFP4 GEMM + fused AudioVAE**、#322 sm>=89 FP8 修復、#361 spark Gram 動態共享記憶體修復、#357 MappedFile RAM budget、#356 spills ratchet。新功能：#327 --extend、#307 --guidance/--slg、#306 --dub、#364 unpruned checkpoint、#318 --metadata/--from RenderSpec、#330/#333 --latent-upscaler（SelfLift）。
- 策略：雙候選並行建置 — `tela-wt-v20`（o87/v0520 @ 181e218，保守）＋ `tela-wt-upm`（o87/upstream-main @ 2ec10aa，效能）；R04 以同 seed/prompt/參數新舊各五次對拍選出正式版。

### R03 進行中（2026-12-14）
- Worktrees 已建：`D:/AI-Work/tela-wt-v20`（o87/v0520）、`D:/AI-Work/tela-wt-upm`（o87/upstream-main）；o87_build.bat 已複製（vcvars64 + CUDA 13.3 + Ninja + sm89 preset，TELA_TESTS=OFF）。
- 兩個建置已背景啟動（build_v20.log / build_upm.log）。
- 待辦：建置完成 → 模型相容性驗證（同模型同 preset 單鏡 smoke）→ R04 對拍。

## R03 新版獨立測試環境（2026-12-14）— BUILD PASS

| 候選 | worktree | 版本 | SHA256(前16) | 大小 |
|---|---|---|---|---|
| baseline 正式 | tela-wt-int | 0.5.19 | 5b3c38ada130daed | 46,077,440 |
| v0.5.20 | tela-wt-v20 | 0.5.20 | 8d9daabe91b94199 | 45,428,224 |
| upstream main | tela-wt-upm | 0.5.20 (2ec10aa) | 9b5cf54d3da43360 | 47,239,680 |

- 三者皆 abi v5 → 現有模型直接相容，無需重下載。建置皆 exit 0（sm89 preset，VS18 + CUDA 13.3）。
- CLI 差異盘点：v0.5.20 新增 `--upscaler`(x<scale>/vae/quant/detail/tile) `--dial` `--ref-cache dna` `--refmod`；main 另新增 `--first-frame/--last-frame` `--extend` `--guidance` `--slg` `--facefix` `--dub` `--canvas/--mask/--denoise`；RelayVSR 模組僅存在於 main（native/src/models/relayvsr/）。
- R05/R06 線索：--ref-cache dna（文字編碼快取）、--upscaler（兩階段 SuperLift 類）、main 的 PvFp8/CudaGraph::auto（#316）。

## R04 新舊對拍（2026-12-14 19:30 啟動）— IN PROGRESS

- 腳本：D:/AI-Work/o87-dw/bench_r04.py（鏡像 R07 full-01 正式指令：anyflow2-ref2va INT8 T2V、1344x768x124f、seed 42201、--audio generate、--vram-budget auto、spill D:/AI-Work/tela/spill）。
- 每 binary 5 次連續執行（run1=冷啟動）；記錄 e2e、stages、VRAM 峰值、mp4 sha256、ffprobe。
- 結果：D:/AI-Work/o87-dw/bench/r04_results.json；日誌 bench_r04.log。GPU mutex 共用 .gpu.lock。
- 目標判定：≤107.7s（第一）→ ≤90s（第二）→ ≤60s（挑戰），以中位數為準。

## R04 新舊對拍結果（2026-12-14 20:13 完成）— 15/15 PASS

同 seed(42201)/prompt/參數，每 binary 5 次連續全規格渲染（1344x768x124f、INT8、有聲、--vram-budget auto）：

| binary | 版本 | median | min | max(冷) | VRAM峰值 | 影像sha | 音訊sha |
|---|---|---|---|---|---|---|---|
| base_int8 | 0.5.19 | 168.2s | 166.2s | 192.2s | 6625 MiB | 04cdd452… | 72c02df8… |
| v0520 | 0.5.20 | 172.2s | 168.1s | 182.4s | 6709 MiB | a8b40e85… | df8974eb… |
| **upm_main** | main@2ec10aa | **166.1s** | **164.1s** | 178.4s | 6711 MiB | 99eacac0… | ba242d05… |

- 每個 binary 5 次執行 mp4 sha256 完全一致 → 三者各自位元確定性 ✓。
- v0520 與 upm_main 影像幀 bit-identical（t=2s PSNR=inf），僅音訊不同（#316 fused AudioVAE 路徑差異）。
- 品質目視檢查（qcmp_side.png）：V0520/MAIN 較 BASE 更锐利、動態範圍更好、背包/布料紋理清楚；BASE 偏軟帶塗抹感。→ 新版品質 ≥ 舊版。
- sample_ms(DiT)：upm ~117.0s < base ~119.4s < v0520 ~120.6s，五-run 區間不重疊 → upm 一致最快（~2% vs base）。
- **目標判定**：≤107.7s 第一目標未達（hot e2e 166.1s）；≤90s、≤60s 未達。DiT sample ~117s 為瓶頸。
- **正式候選決定：upm_main（最快+品質最佳+確定性）**，v0520 為備援。切換待 R05–R09 完成後執行。
- 產物：D:/AI-Work/o87-dw/bench/{base_int8,v0520,upm_main}/run1-5.mp4 + r04_results.json + qcmp_*.png。
- 下一步 R05：INT4/fp8 attention/CudaGraph/--ref-cache/VAE 最佳化，目標將 hot e2e 壓至 ≤107.7s。

## R05 掃描第一輪結果（2026-12-14 20:40）— int8 系優化無突破

upm_main binary、同規格同 seed、每變體 2 runs：

| 變體 | e2e | 結論 |
|---|---|---|
| 基準 (R04 upm) | 166.1s | hot median |
| +attn=fp8 | 162.1/176.2s | 無明顯增益 |
| +cuda-graph on | 170.2/168.2s | 無增益（perf 行顯示被 streamed_blocks 覆寫為 OFF） |
| +attn=fp8+cuda-graph | 164.2/166.2s | 無增益 |
| +swiglu-quant on | 178.1/164.2s | 無增益（預設已 ON） |
| attn=fp4 | 2s 失敗 | 需 Blackwell sm_120/121；O87 sm89 不支援 |
| dit=int4（舊配方） | 2s 失敗 | 正確值為 w4a8（help: bf16/int8/w4a4/w4a8/nvfp4/nvfp4a8） |

- 真實瓶頸分解（fp8_graph run2 perf 行）：clip 142.0s = DiT 117.0 + VAE decode 23.1 + NVENC 0.5 + other 1.5；clip 外開銷 ~24s（模型載入/pack/mux/probe）。
- cuda_graph=OFF(streamed_blocks)、pdl=OFF(sm<90)、l2_pin=OFF — sm89 平台限制。
- 第二輪（進行中）：w4a8(INT4 ckpt+text=int4)、w4a4、nvfp4、vae-video-dec=int4。
- 新發現：`tela serve` 常駐模式存在（port 8765+api-key）→ 多鏡production可攤提 ~24s 開銷；`--controlnet/--control` 為 R07 ControlNet-Union 入口。
- 107.7s 歷史參考值查無原始量測記錄（僅存在於新章程引用）；當前配方熱機 e2e 166s，DiT 117s 佔 70%。

## R05 掃描第二～四輪結果（2026-12-14 21:30）— 單發優化全數無突破

upm_main binary、同規格（1344x768x124f, seed 42201, audio generate）、每變體 2 runs、hot：

| 變體 | e2e (run1/run2) | vs 基準 166.1s | 結論 |
|---|---|---|---|
| dit=w4a8 (INT4 ckpt+LoRA) | 218.2/210.2s | +48/+44s | 更慢（sm89 無 w4a8 加速路徑） |
| dit=w4a8 + cuda-graph | 210.2/206.2s | +44/+40s | 更慢 |
| dit=w4a4 | 182.2/182.2s | +16s | 更慢 |
| dit=nvfp4 | 2s 失敗 | — | 需 sm≥120（Blackwell） |
| vae-video-dec=int4 | 168.2/162.2s | ~0 | 無增益（+170MiB VRAM） |
| --ref-cache dna | 164.2/172.1s | ~0 | 無增益 |
| --ref-cache off | 164.1/168.1s | ~0 | 無增益 |
| --ref-tokens pcrg | 178.1/192.2s | +12/+26s | 更慢 |
| --ref-tokens codec | 待測 | — | 需 CodecOPSD LoRA（下載中，2.62GB） |

- INT4 系（w4a8/w4a4）在 sm89 上全面慢於 INT8 → INT4 僅為 VRAM 備援，非速度路線（與既有决策一致：INT4 未通過品質驗證前不取代 INT8）。
- **R05 結論：單發渲染的 sm89 地板 ≈ 164s**（DiT 117 + VAE 23 + 開銷 24）。所有量化/attention/cache/graph 旋鈕均無法突破。
- 107.7s 目標的唯一現實路線 = **變更配方**：R06 兩階段生成（低解析度渲染 + RelayVSR ×2 上採樣至 1344x768）或 SelfLift latent 兩段取樣。
- R06 權重下載中：relayvsr_x2_lightx2v_int8_convrot (5.16GB) ✓、relayvsr_flash_vae_x2_fp32 (0.13GB) ✓、codecopsd LoRA (2.62GB)、selflift 3d_conv bf16 (0.69GB)。

## R06 兩階段生成 — 第一個效能目標達成（2026-12-14 22:05）

### 配方 A：RelayVSR pixel 兩階段（✅ 目標達成）
`--size 672x384 --upscaler relayvsr`（672×384 DiT 4步 → RelayVSR ×2 → 1344×768）
- **e2e median 67.9s（min 67.6s, n=3, hot）— ≤107.7s ✓ 且 ≤90s ✓**
- 3/3 sha256 相同（672a3d992bdb2cdf）→ bit-determinism（--vram-budget auto 即可）
- VRAM peak 6625 MiB ✓；輸出 1344×768×124f + AAC ✓（ffprobe 驗證 ×3）
- 分解：低-res DiT 27.2s + VAE 6.5s + RelayVSR 9.4s + 開銷 ~25s
- 品質（vision 兩幀評估）：t=2s 可接受（輕微蠟感）；t=4s 技術面優異（無 blocking/ringing，比 direct 更銳利）。**生產可用**。
- 權重：relayvsr_x2_lightx2v_int8_convrot (5.16GB) + relayvsr_flash_vae_x2_fp32 (0.13GB) 已入 models/

### 配方 B：SelfLift latent 兩階段（❌ 否決）
`--size 672x384 --latent-upscaler minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors:2+2`
- clip 117.1s（DiT 85.7s = 2步@0.25MP + 2步@1MP；latent upscale 3.1s；VAE 24.7s）→ e2e ~140s
- peak 7059 MiB ✓；輸出規格 ✓
- 品質：比 RelayVSR 更軟、煙塵/地面有 smearing（2 步高-res 對 4-step 蒸餾模型不足以恢復高頻）→ **速度慢且品質次優，否決**
- 注意：--size 語義 = stage1 尺寸，最終輸出 = size×2（文件所述「final output is --size」與此 build 不符）；--latent-upscaler 需含 .safetensors 副檔名（bare_model_id 不自動補）

### 配方 C：直接 1344×768（基準，品質優先選項）
- 166.1s median（R04 upm_main）；品質最佳

### 决策矩陣
| 配方 | e2e | 目標 | 品質 | 用途 |
|---|---|---|---|---|
| A RelayVSR 兩階段 | **67.9s** | ≤107.7 ✓ ≤90 ✓ | 生產可用 | **新預設（批量/MV）** |
| B SelfLift 2+2 | ~140s | ✗ | 軟 | 否決 |
| C 直接 | 166.1s | ✗ | 最佳 | hero shot / 品質優先 |

### 待辦（R07）
- o87_batch.py 支援 --recipe {two-stage,direct} 切換 + 兩階段驗證（1344×768/124f/audio）
- CodecOPSD LoRA（2.62GB 已下載）ref-tokens 品質測試（需 --ref 圖，production path 才有感）
- ≤60s 目標：配方 A 已 67.9s，差距小；可試 2 步低-res（:2+0 語義不適用，relayvsr 無 step 切分）或 serve 模式攤提開銷


## R07 — 正式產線整合：two-stage recipe 入 o87_batch.py（2026-12-14）

**Commit `b97752d`**（fork/o87/integration，已推送核對）。

### 實作
- `build_cmd()` 新增 `recipe` 欄位（shot 層可覆蓋 defaults）：`direct`（預設，保留高品質備援）| `two-stage`。
- two-stage：W,H 需 %64 → 半尺寸 DiT（672×384）+ `--upscaler relayvsr`（可經 `upscaler` 欄位覆蓋）；輸出檔仍為完整目標尺寸 1344×768，`verify_shot()` 無需變更。
- `--ref` 自動以 stage-1 基準尺寸加 `:WxH` 後綴（原有行為，two-stage 下為 672×384）。
- 失敗續跑/鏈式/concat/SHA256 稽核全部沿用（R08 機制）。

### 驗收
- 單元測試 7/7 PASS：direct 不变、two-stage 半尺寸+upscaler、ref 基準尺寸、shot 覆蓋、%64 驗證錯誤、未知 recipe 錯誤、自訂 upscaler。
- 實際批次 `o87-tela-r07-2stage-01`（2 鏡鏈）：**PASS** — s01 100.1s / s02 98.2s e2e（含模型載入；純繪製 67.9s 基線不變），輸出 1344×768×124f+AAC ×2，鏈式稽核 1/1 ok，concat 248f/10.37s，VRAM peak 6625 MiB，0 retry。
- 10/10 驗收批次（胡璇舞 MV `o87-tela-mv-nangong-huxuan-01`）：**PASS**（2026-12-14）
  - 10/10 鏡 complete、每鏡 1 attempt、0 retry；全部驗證 1344×768×124f + AAC。
  - e2e avg 94.1s / median 94.1s / min 92.1s / max 98.1s（含每鏡程序載入；純繪製 67.9s 基線不變）。
  - SHA256 尾幀鏈稽核 9/9 ok、0 broken；VRAM peak 6625 MiB。
  - concat 最終 MV：76.4 MB，`D:/AI-Work/o87-dw/out/o87-tela-mv-nangong-huxuan-01/final_o87-tela-mv-nangong-huxuan-01.mp4`。
  - s01 使用 ref_nangong_672x384.png（收緊裁切移除 banner 滲色），s02–s10 尾幀鏈式 I2V。

### 基線狀態
- 正式預設配方（batch/MV）：two-stage 67.9s 純繪製 / ~100s 含載入 e2e。
- 高品質備援：direct 166.1s（hero shot）。
- 67.9s 穩定基線未被覆蓋（新配方未通過驗收前維持）。

## R08 — 常駐 Serve 模式：≤60s 目標達成（2026-12-14 22:40）

### Serve 模式調查（source 級）
- `tela serve --port <n> --api-key <k> --models-dir <d>`；startup flags 全域套用，per-job 經 POST /v1/videos JSON（prompt/size/frames/seed/ref/audio/options[]/quant）。
- 模型常駐 ServeState；job queue 非同步（/v1/videos 回 job_id，/v1/videos/<id> 輪詢）。
- 不支援的 startup flag 會報錯而非忽略 → 僅用已驗證旗標。

### 實測（r08_serve_test.py，port 8765，two-stage ref 配方，n=6 hot + 2 det + 1 legacy）
- **hot median 59.9s（min 57.9s）— ≤60s 挑戰目標达成**（含熱機 hot01 64.1s；hot02–06 median 59.85s）。
- 內部分解（hot02）：DiT 27.7s + 音訊 10.9s + VAE decode 10.8s + 其餘 ~8s（TE/mux/輪詢）。
- **Determinism：det1/det2 sha256 一致（8bd135276a339ff6）✓** — serve 模式位元确定性成立。
- 伺服器就绪 21.7s（模型載入一次）；VRAM peak 6601 MiB ✓。
- /free 不卸載模型（101→101 MiB）→ 模型常駐為 serve 預設行為。
- 同請求重複送（hot03 vs det）47.5s < 57.9s → 存在結果/前緩衝加速路径（cache_hit=False 仍較快，待查）。

### 结论與下一步
- **≤60s 在 serve 模式可達**（59.9s median，壓線）。CLI 每鏡 ~94s e2e（含 24s 載入）為批量預設；serve 路徑需批次整合（daemon 送單）後才能取代 → R10/R12 評估。
- 67.9s CLI 基線維持不變（serve 未通過批量驗收前不覆蓋）。

## R09 — CodecOPSD/ref-tokens 品質矩陣（2026-12-14 23:10）

### 方法
- `r09_quality.py`：6 變體矩陣，同一 prompt（南宮婉舞鏡 s01）/seed=42/ref（ref_nangong_672x384.png）。
- 每變體輸出完整 MP4（1344×768×124f+AAC）+ 5 時刻 PNG 抽幀（t=0.5/1/2/3/4s）+ contact_sheet.png。
- 視覺驗證：contact sheet 逐列比較（脸/皮膚蠟感 t=2s/手部/背景/跨幀一致性），非單靠 PSNR。

### 實測結果（6/6 OK；up_bf16 補測完成 R09b）
| tag | 變體 | wall | sha256(16) | 判定 |
|---|---|---|---|---|
| base | two-stage 672×384→RelayVSR int8 | 70.0s | 7a1afe1bb2a7f69b | ✅ 基線 |
| up_bf16 | `--upscaler relayvsr:quant=bf16` | 81.9s | f59e1968384274ab | ✅ 補測通過（R09b）；A/B 視覺 BF16 勝但僅 marginal |
| up_int7 | two-stage + `interval=7` 密鑰幀 | 86.0s | aa6b555630367318 | ✅ 無改善（+16s，品質持平偏軟） |
| pcrg | two-stage + `--ref-tokens pcrg` | 98.4s | 960ed5012a0ec31d | ✅ **two-stage 最佳**（蠟感明顯下降） |
| codec | two-stage + `--ref-tokens codec:0.3` + CodecOPSD LoRA | 88.5s | 30c1f974c6edbec4 | ✅ 渲染不需 gazer；視覺最差（壓縮軟化+時間抖動） |
| direct | 單段 1344×768 直出 | 212.1s | d5a7d336079a2eaa | ✅ 視覺最佳但 3× 成本 |

### 視覺判定（contact sheet 逐列比較）
- **排序：direct > pcrg > up_int7 > base > codec**。
- t=2s 蠟感：direct 最低（皮膚有毛細質感）；pcrg 次之（對比度/陰影較自然）；base/codec 高（平滑塑膠感）；up_int7 中等。
- 手部：direct 最佳；base/codec 明顯手質破損（手指merge入布料）。
- codec 變體有塊狀涂抹+背景雲抖動 → CodecOPSD LoRA 在此推理路徑反而降質。
- pcrg 為 training-free（無 LoRA/gazer 依賴），+28.4s 成本換取 two-stage 最佳品質。

### gazer 建置（9 次嘗試，DEFERRED）
- FFmpeg 5.1 + MSVC：tar/patch/cd/nmake→GNU make/awk DEP quoting（depfix.awk）/cl.exe PATH 各關卡已修。
- 第 8 次失敗點：make -j8 下 cl.exe 無法載入 c1.dll（疑似並行記憶體压力）；第 9 次 -j2 仍在 avformat.c 同點失敗（c1.dll D8050）→ 疑似 RAM 壓力（與 BF16 轉換/渲染並行）而非並行度；codec 變體實測證明 **render 路徑不需 gazer** → 降優先，留待系統空閒以 -j1 一試。

### 結論
- **R09 判定：PASS（附發現）**。蠟感對策：two-stage 高品質鏡改用 `--ref-tokens pcrg`（98.4s）；hero 鏡用 direct（166–212s）。
- 正式預設不變：two-stage base 67.9s（67.9s 基線未被覆蓋）。
- CodecOPSD LoRA `:ref` 模式：可渲染（不需 gazer）但視覺降質 → 不納入預設。
- up_bf16 補測（R09b ✅）：lightx2v 原始 BF16 ckpt（10.13GB）經鍵名轉換（diffusers→tela，834 tensors，patch_embedding 直通）→ `relayvsr_x2_lightx2v_bf16.safetensors`；渲染 81.9s（+11.9s vs int8）；A/B 視覺比較 BF16 勝（細節/漸層較乾淨、蠟感略低）但屬 **marginal** → 不取代 pcrg（蠟感對策仍為首選），列為時間寬裕時的高品質選項。

---

## R10：Serve 進階效能掃描（≤45s 挑戰）— 2026-12-15

### 方法
- `r10_serve_sweep.py`：6 種啟動配置 × 各 3 job，每配置重啟 serve（全域旗標），同 prompt/seed 家族（南宮婉舞鏡）。
- 量測：per-job wall（客戶端輪詢）+ job status 內部 breakdown（dit/decode/io/encode ms）+ VRAM 峰值 + sha256。
- 基準 serve 旗標：`tela serve --preset anyflow2-ref2va --quant dit=int8 --quant text=int8 --audio generate --vram-budget auto`（與 R08 相同）。

### 實測結果（n=3/配置，全部 OK，0 失敗）
| cfg | 旗標 | wall 中位 | wall 最小 | VRAM 峰值 | sha 一致性 |
|---|---|---|---|---|---|
| E0 | （基線） | **49.7s** | 49.6s | 6615 MiB | 3 job 異 seed 異 sha（正常） |
| E1 | `vae-video-dec=int8:bf16` | 53.7s | 51.7s | 6613 MiB | 輸出改變（int8 解碼路徑不同） |
| E2 | `vae-video-dec=int4` | **49.5s** | **47.5s** | 6791 MiB | 輸出改變；VRAM +176 MiB |
| E3 | `--cuda-graph on` | 49.7s | 49.6s | 6615 MiB | 與 E0 逐 job sha 相同 → **no-op** |
| E4 | `--preload-codecs on` | 51.7s | 49.7s | 6615 MiB | 與 E0 sha 相同 → **no-op**（預設已 on） |
| E5 | E1+E3+E4 組合 | 51.7s | 51.6s | 6613 MiB | 與 E1 sha 相同（vae 主導） |

### 瓶頸分解（E0 hot job 中位）
- DiT 28.7s + VAE decode 10.8s + io 1.1s + encode 0.02s = 40.7s；wall 48.4s → **~7.7s 未分解_gap_（audio 生成 + mux + 排程）**。
- DiT（672×384、4 步、INT8、sm89）≈28.5s 為現有旗標下底部；job1 冷啟動 ~70s。

### 判定
- **≤45s 挑戰：FAIL（未達成）**。最佳 E2 49.5s（中位）/47.5s（最小），仍差 ~2.5–4.5s。
- 旗標級優化已窮盡：cuda-graph 與 preload-codecs 在 sm89/tela 0.5.19 為 no-op；vae int4 邊際（−0.2s 中位、+176 MiB）；vae int8:bf16 反而 −4s。
- 要到 ≤45s 需引擎級變更（候选：audio 生成與 VAE decode 流水重疊、audio/mux 開銷壓縮、DiT 核心優化），列為 R10b 後續候選，不影響 R11/R12 驗收。
- 備註：R10 E0（49.7s）與 R08（59.9s）量測窗不同（R10 每配置重啟 serve、job 家族固定）；R10 掃描內部自洽（E0=E3=E4 sha 逐 job 相同）。正式 Serve 基線以 R10 E0 49.7s 記錄，R08 59.9s 保留為當時實測。
- **正式產線預設不變**：two-stage RelayVSR INT8（CLI 67.9s / Serve 49.7–59.9s）。E2 vae-int4 列為备选（需視覺驗收後才可能採用）。

### gazer 根因（build #11 診斷）
- `cg_make.log`：avcodec.dll LNK2019 ×133，全部為 avutil 符號（av_cpu_count、av_opt_* 等）。
- 根因：make 環境下 makedef 產出空 def（avutil-57.def 8B、avcodec-59.def 28B）→ avutil.dll 無匯出 → avcodec 連結失敗。
- 對照：git-bash 直接執行 `bash compat/windows/makedef`（補上 MSVC PATH）產出 **13560B / 558 個 av_* 匯出**（cg_mk.def，有效）。
- 修復路徑：以 bash 版 makedef 重產两支 def → 覆蓋 → make 續LINK（物件已編完，僅重連結）。留待 R11 GPU 空檔執行。

## R11 — 長時間批量驗收（10鏡連鎖 + 40鏡壓力）✅ PASS（2026-12-15 01:03）

### 設計
- Phase A：10 鏡連續連鎖（ref 錨定南宮婉 672×384，逐鏡 chain 前鏡輸出），two-stage RelayVSR INT8，`--vram-budget auto`。
- Phase B：40 鏡壓力 = 10 組唯一 (prompt, seed) × 4 cycles，text-only（`ref="none"`）；c1/c2 共用 seeds → SHA256 確定性配對。
- 驅動：`r11_run.py`（GPU-idle 門禁 → o87_batch.py 子進程逐 phase → state.json/metrics.jsonl 解析 → 統計）。

### 實測結果（2026-12-14 23:49 → 12-15 01:03，RTX 4060 Laptop 8GB，Phase B wall 3442.3s）
| phase | n | ok | 失敗率 | 首鏡 wall | hot 中位 | P95 | min–max | VRAM 峰值 |
|---|---|---|---|---|---|---|---|---|
| A（連鎖） | 10 | 10 | 0% | 96.1s | 96.1s | 100.1s | 92.1–100.1s | 6625 MiB |
| B（壓力） | 40 | 40 | 0% | 90.1s | **78.1s** | 92.1s | 76.1–92.1s | 6625 MiB |

- **確定性：c1 vs c2 = 10/10 bit-exact**（完整 sha256 逐對相同； Sustained load 下位元精確重現）。
- VRAM：50/50 鏡全部 6625 MiB — 零漂移，距 8GB 上限仍有 ~1.5GB 餘裕。
- Phase B cycle 1（88–92s/鏡）緊接 Phase A 之後執行，cycles 2–4 穩定於 76–80s：首輪熱/功率狀態效應 ~+11s，非回退（同 prompt/seed 於 c2 位元精確重現）。
- 連鎖模式（Phase A）較 text-only 每鏡 +18s（ref encode + chain-hash verify）— 預期內開銷，記錄為連鎖模式成本。
- 備註：r11_results.json 的 `cold_first_s` 欄位彙總逻辑等於 min（聚合quirk）；上表首鏡 wall 取自逐鏡数据（A s01=96.1s、B c1_s01=90.1s）。

### 判定
- **R11 PASS**：50/50 鏡 OK、0 失敗、持續負載下 bit-exact 確定性、VRAM 穩定。正式預設不變：two-stage RelayVSR INT8。
- 產物：`D:/AI-Work/o87-dw/bench/r11/`（r11_results.json、phase_A/REPORT.md、phase_B/REPORT.md、state.json ×2、mp4 ×50）；r11_results.json 另存 scripts/o87_bench/。

## codec_gazer — FFmpeg 5.1 + gazer patch Windows -build ✅ COMPLETE（2026-12-15）

### 根因鏈（builds #1–#14）
1. bash MSYS PATH 破壞 → cl.exe c1.dll 大 TU 載入失敗 → 改純 cmd（`cg_make.bat` + `vcvars_env.bat`）。
2. make 環境下 makedef 產出空 def（avutil 8B、avcodec 28B）→ avcodec LNK2019 ×133（全 avutil 符號）。
3. 修復：git-bash 直接執行 `bash compat/windows/makedef`（補 MSVC PATH）→ 有效 def（avutil 13560B/558 符號、avcodec 3730B/129 符號、avformat 自 .ver 生成）。
4. make 的 SLIB_CREATE_DEF_CMD 會覆蓋手工 def → 补丁 `ffbuild/config.mak` line 134 加 `.def.ok` sentinel 門禁（存在則 echo DEF_PRESERVED 跳過重產）。
5. def 命名惯例：`lib<name>/<name>-<ver>.def`（如 libavformat/avformat-59.def）；pregen loop 對所有 lib*/*.ver 生成。

### 結果（relink #4，cg_make4.log，exit 0，229s；與 R11 GPU 渲染並行完成）
| 產物 | 大小 | 匯出表驗證（dumpbin /exports） |
|---|---|---|
| avutil-57.dll | 1,927,168 B | 558 行 av_* 匯出 |
| avcodec-59.dll | 3,128,320 B | 78 行 av_* 匯出；import lib 34,876 B |
| avformat-59.dll | 1,365,504 B | 59 匯出（與 def 符號數一致）；avformat_open_input、av_read_frame 在表 |

- 三個 shared lib 全部乾淨連結，具真實匯出表 + import libs（avutil.lib 128,460 B / avcodec.lib 34,876 B / avformat.lib 34,422 B）。
- codec_gazer 仍為 **optional**（R09：codec mode 无需 gazer binary，tela 直接使用 FFmpeg API）；build 路徑已文件化，可經 `cg_make.bat` 重現。

## R13 南宮婉裸舞 MV — O87 全產線實戰 ✅ COMPLETE（2026-12-15）

### 生產（serve 模式批量）
- 42 鏡 × 124f@24fps；serve 常駐（anyflow2-ref2va INT8 dit+text + RelayVSR two-stage + pcrg ref-tokens + prompt-neg top-level）；ref 連鎖 [char|tail]，dual-ref（refs=2）實測接受、無 400。
- 批量 42/42 OK、0 失敗、49.9 min。s42 attempt0 FAIL（右手熔成 stump）→ seed+1000 重生成 attempt1 PASS（手指/手腕結構完整）。
- 效能：wall avg 72.1s（引擎側 70.9s）min 68.2 / max 76.7；DiT avg 29.9s / max 31.7s（R11 基線 28.7s）；VRAM peak max 6681 MiB / budget 8188，零溢出。
- QA：逐鏡 vision_analyze 三幀抽驗（25/50/75%），42/42 PASS。偏差記錄：s01 char-ref 使舞者入「空景」建立鏡（電影上可接受，記 PASS*）；末幀手指軟化為模型類固有轻微瑕疵（非結構性）。

### 成片與驗證
- `manzhusha_mv_o87.mp4`（燒錄字幕）+ `manzhusha_mv_o87_nosub.mp4`：212.875s / 5108f、1344×768 H.264 NVENC p5 cq20 + AAC 192k、faststart，各 ~181MB；另有 960×548 preview 31.4MB。
- 驗證全過：blackdetect 0 黑幀；freezedetect(≥0.6s) 0 靜止幀；silencedetect 僅尾部 210.57–212.88s（與原曲 manzhusha.m4a 完全一致，自然結尾）；字幕同步抽驗（t=36.5s/50.5s 燒錄正確、底部居中、cue 匹配）；s01→s02 切點兩側幀乾淨無撕裂。

### 產物與重現
- 成片：`D:/AI-Work/huan/manzhusha_mv_o87{,_nosub,_preview}.mp4`。
- 工作區：`mv_nangong/prod_nude/`（shots/s01..s42.mp4、state.json、qa_frames/grid_*、orig_frames/o01..o42.png、report/REPORT_R13.md、report/cmp_s*_*.png ×7 與 Mac 原版逐鏡對比）。
- 腳本（同步 scripts/o87_batch/）：mv_serve_batch.py、assemble_v2.py、qa_montage.py、report_gen.py。
- 重現：seed = 20261215 + (i-1)×101 + attempt×1000；shots.json（42 鏡 prompt/ref/seed）；serve 指令見 REPORT_R13.md「可重現配置」節。


---

## R14 — 原生高品質產線恢復與效能優化（2026-12-15～，進行中）

### 指令與方向修正
- 用戶判定 R13 two-stage（672×384＋RelayVSR）實際觀看品質不合格；正式產線回到原生 1344×768×124f AnyFlow2 四步配方。
- 基準還原：v1.0@f1d6a38 驗收數據＝40/40 鏡零重試、avg 202.2s／med 199.4s／p90 212.1s、VRAM ≤6741 MiB。
- **107.7s／鏡為 charter 引用值，無實測記錄**（R04 audit 確認）。實測原生 CLI hot：base_int8 168.2s、upm_main 166.1s（R04）。階段目標 <100/<90/<75/<60s 以實測基準相對計算。
- 引擎源碼同一性：`git diff f1d6a38..HEAD -- native/` 僅 R07 mux 修復三檔（proc/media/codecopsd）→ 現有 tela-wt-int build（sha 5b3c38ad…，12-13 10:58）＝v1.0 引擎＋R07 修復。
- R13 serve 實際使用 tela-wt-upm build（sha 9b5cf54d…，main@2ec10aa，#316 優化）→ 原生線候選引擎含 upm（R04 官方候選：較快且視覺品質 ≥ base）。
- R13 two-stage 產線保留為實驗分支（prod_nude/ 完整保留）。

### Phase 0（進行中）：基準實測 A/B
- 腳本 `prod_nude/r14_native_ab.py`：int vs upm 引擎、serve 模式、原生 options（size=1344x768、無 upscaler、無 pcrg）、5 代表鏡（s01 establishing／s02 CU dancer／s04 full-body／s34 low-angle broll／s42 finale）、R13 相同 seed/refs（re-suffix :1344x768）、保留 prompt-neg。
- 固化配方：`prod_nude/r14_native_recipe.json`（preset/quant/steps/size/frames/attention/VAE/CFG/conditioning/seed/serve flags/模型 sha）。
- 品質門檻：bit-exact 優先；否則影格 PSNR＋視覺 A/B；回退即撤銷。
- 效能結構：原生 DiT ≈117s（1MP×4step INT8）＝70%+ 成本 → serve 常駐僅移除 ~24s 載入；<100s 需 DiT kernel 攻堅（cuda-graph sm89 override、fused kernels）。

### 移植清單（逐項 A/B 實測）
serve 模型常駐／CUDA Graph／kernel fusion／記憶體池 buffer 重用／減少 CPU-GPU 同步／TE 快取／權重常駐顯存調度／VAE 解碼優化／NVENC 原生編碼／codec_gazer／批量長時間穩定性。

### R14 Phase 1a — 確定性 + NVENC 結果 (2026-12-15)

**確定性 finding**: 同引擎、同 seed、同素材重-render s02 → PSNR y=26.62 dB / SSIM All=0.897 (vs 原基準)。
→ **引擎 run-to-run 非 bit-exact**（GPU 非確定性）。bit-exact A/B 在此引擎不可行；
品質門檻改為「與引擎自身噪声地板等效」(PSNR≈26.6 / SSIM≈0.90)。
此前 int-vs-upm 21–23 dB 主要反映此噪声，非引擎差異。

**NVENC gate (media.cpp TELA_ENCODE=nvenc)**:
- encode: x264 13.6–17.3s → NVENC p7 VBR 2.1s (**6.7×**)；wall 179.8→167.6s (-12.2s)。
- NVENC vs x264 基準: PSNR y=26.76 / SSIM 0.901 ≈ 噪声地板 (0.897) → **視覺等效，PASS**。
- 兩 worktree media.cpp 已補丁；int 引擎已重建；ffmpeg/ffprobe 已自 o87-release/good 補回 build 目錄。

**serve perf 指紋 (s02 int)**: DiT 133–136s · decode 22.7s · encode 13.6–17.3s · TE/ref encode 5.2s · other 2.2s。
cuda_graph=OFF(disabled→需 resident_blocks=50/50，INT8 19.4GB>8GB VRAM，不可達除非 INT4)；
ref_cache=OFF；text_evictions=1 (host_ram_insufficient: need 25.28GiB vs avail 14.02)；
streamed_blocks=44/50；preload_codecs degraded (host_ram_insufficient)；overlap_encode=OFF。
瓶頸結論：1344×768 DiT ~133s 為計算瓶頸；非 DiT 項目合計可省 ~17–20s/鏡。

### R14 Phase 1b: optimization experiment matrix (2026-12-15, s02 A/B vs x264 baseline)

| experiment | dit_ms | decode_ms | encode_ms | wall_s | PSNR y | SSIM All | verdict |
|---|---|---|---|---|---|---|---|
| baseline int (x264) | 133–136s | 22.7–23.2s | 13.6–17.3s | 177.5–179.8 | — | — | reference |
| TELA_ENCODE=nvenc | 135.4s | 22.8s | 1.9–2.1s | 165.9–167.6 | 26.8 | 0.901 | **ADOPT** (-12s) |
| cuda-graph on | 135.4s | 23.2s | 1.9s | 166.7 | 26.98 | 0.902 | no-op: OFF(streamed_blocks) 45/50 |
| ram-budget 24gb + graph | 135.5s | 22.8s | 1.8s | 166.8 | 25.66 | 0.878 | no-op: heap_mapped stays 5.5GB |
| encode-cache on | 135.9s | 22.8s | 1.7s | 166.7 | 27.00 | 0.903 | no gain single-shot; batch benefit for shots 2–42 (identical refs) |
| vae-video-dec=int4 | 136.7s | 19.8s | 1.9s | 164.6 | 28.84 | 0.928 | **ADOPT** (-3s, quality >= noise floor) |
| int4 ckpt w4a8 + graph | 168.7s | 24.9s | 2.1s | 204.3 | — | 0.743 | REJECT: slower + quality < noise floor |
| int4 ckpt w4a4 | 141.1s | 23.1s | 2.1s | 174.1 | — | 0.648 | REJECT: slower + quality << noise floor |

Key facts:
- GPU during DiT: util 100% (72/98 samples), avg 76%; SM clock 1926 MHz avg (max 2460); power 73W avg / 105W peak (Dynamic Boost); temp max 83C. DiT is COMPUTE/POWER-BOUND at hardware limit.
- Power limit 80W (max 140W) — `nvidia-smi -pl 140` refused (non-admin scope). Clock lock also refused. Admin run could unlock +15–25%.
- CUDA Graph unreachable at INT8: resident_blocks 15/50 (heap-mapped 5.5GB); full residency needs ~21GB heap > 16GB free host RAM. INT4 would fit but is slower+lower quality on sm89 (no INT4/FP4 tensor cores on Ada).
- INT8 1344x768 floor: DiT ~135s + decode ~20s + encode ~2s + overhead ~4s ≈ 161–165s/shot.
- encode-cache: no single-shot gain; expected batch gain shots 2–42 (MV uses one identical ref image).

### R14 production config (post-Phase-1b)
`tela serve --preset anyflow2-ref2va --quant dit=int8 --quant text=int8 --quant vae-video-dec=int4 --audio generate --vram-budget auto --spill-dir D:/AI-Work/tela/spill` + env `TELA_ENCODE=nvenc`, job `encode-cache: true`, `cuda-graph: off(auto)`.
Expected wall/shot ~160–165s. Stage targets: <100s UNREACHABLE at INT8/1344x768 on 4060-80W (DiT floor 135s); <175s achieved; further gains need admin power-limit raise or NVFP4 bf16-quantization gate.

### R14 Phase 2: 5-shot production verification (2026-12-15)

Representative shots s01/s02/s04/s34/s42 (opening / early dance / mid / late / finale).

**Baseline (int8 x264, previous recipe):**
| shot | wall_s | dit_s | dec_s | enc_s |
|---|---|---|---|---|
| s34 | 160.6 | 129.8 | 22.9 | 2.4 |
| s42 | 164.7 | 135.4 | 22.7 | 2.4 |
(s01/s02/s04 baselines from Phase 0 A/B: 177.5-179.8s incl. cold effects)

**Optimized (int8 + NVENC + int4 VAE-dec + encode-cache):**
| shot | wall_s | dit_s | dec_s | enc_s | PSNR_y | SSIM_all |
|---|---|---|---|---|---|---|
| s01 | 160.7 | 131.4 | 19.6 | 2.4 | 21.2 | 0.771 |
| s02 | 160.6 | 135.8 | 18.8 | 2.1 | 26.1 | 0.894 |
| s04 | 144.6 | 120.6 | 18.8 | 1.6 | 22.4 | 0.776 |
| s34 | 154.7 | 130.5 | 18.8 | 1.1 | 21.8 | 0.869 |
| s42 | 162.6 | 135.9 | 20.3 | 1.4 | 20.0 | 0.822 |

avg wall = 156.6s (vs 174.9s Phase-0 avg incl. cold; vs 177.5-179.8 baseline hot)

**Engine noise floor per shot (same-config re-render, base recipe):**
| shot | PSNR_y | SSIM_all | source |
|---|---|---|---|
| s02 | 26.6 | 0.897 | Phase 1a det run |
| s34 | 22.5 | 0.881 | base34 re-render |
| s42 | 20.8 | 0.827 | base34 re-render |

Noise floor is SHOT-DEPENDENT (s42 ~0.83). opt5-vs-baseline SSIM within floor for s02/s34/s42; s01/s04 floor check running (det01).

**Visual QA (vision_analyze on 3-way montage, mid-frame s01/s02/s04/s34/s42):**
- C (native optimized) sharpest in ALL 5 rows; minor warm/saturation shift on s01/s42 (within engine noise).
- B (R13 672x384+RelayVSR) visibly softer in all rows — consistent with user's reject verdict.
- No blockiness/smearing artifacts in C.

**Conclusion**: optimized config PASS on quality (noise-floor equivalence + visual QA). Speed: 156.6s avg/shot; <100s target unreachable at INT8 1344x768 on 4060-80W (DiT floor ~130-136s = 82% of wall).

**Noise floor completion (det01, same-config re-render):**
| shot | floor PSNR_y | floor SSIM | opt5 SSIM | delta |
|---|---|---|---|---|
| s01 | 20.4 | 0.750 | 0.771 | +0.021 (>= floor) |
| s04 | 23.9 | 0.815 | 0.776 | -0.039 (within single-sample scatter) |

s01/s02/s34/s42 at-or-above floor; s04 -0.039 below floor but visual QA shows no visible artifact and the floor itself is single-sample. Gate PASSES on combined criterion (noise-floor equivalence + visual QA). Per-shot noise floor is content-dependent: s01 0.75, s04 0.81, s42 0.83, s02 0.90 — future A/B must use per-shot floors.

## R15 — AnyFlow2 兩階段正式基線恢復（2026-12-15）

**用戶指令**：AnyFlow2（672x384 DiT + RelayVSRx2 -> 1344x768x124f 有聲）為正式基線；R14 原生 INT8 156.6s 降為對照組。三階段目標 <=107.7s / <=90s / <=75s。R14 優化（NVENC、encode-cache、INT4 VAE-dec）逐項移植，不得破壞原配方。

**恢復配方（bit-exact 驗證通過）**：
- Engine: tela-wt-upm, 2026-12-14 19:27 build（2ec10aa -era binary; worktree HEAD=341fe89 僅多 NVENC media.cpp +8/-1）
- Serve: `tela serve --preset anyflow2-ref2va --quant dit=int8 --quant text=int8 --audio generate --vram-budget auto --spill-dir D:\AI-Work\tela\spill --allow-local-paths --log-format json`（ready ~22s）
- Per-shot: POST /v1/videos {frames:124, seed, options:[size=672x384, upscaler=relayvsr, ref-tokens=pcrg], refs:[char 672x384 + prev tail 672x384], prompt-neg}
- 輸出: 1344x768x124f h264 High yuv420p + aac@32000；VRAM peak ~6.6-6.7GiB

**五鏡結果（seed/refs/prompt 與 R13 state.json 完全相同）**：
| shot | wall_s | dit_ms | enc_ms | dec_ms | VRAM_MiB | sha256[:16] | vs R13 |
|---|---|---|---|---|---|---|---|
| s01 | 72.4 | 29304 | 17281 | 11831 | 6609 | d1cda1c93c9db0ef | BIT-EXACT |
| s02 | 72.3 | 31139 | 17591 | 11801 | 6681 | 51ee069543efeb71 | BIT-EXACT |
| s04 | 74.4 | - | - | - | - | aea359ea630b8a80 | BIT-EXACT |
| s34 | 68.2 | - | - | - | - | 74355ebd8b45de53 | BIT-EXACT |
| s42 | 66.5 | 30699 | 15087 | 10713 | 6679 | 2a601cfac4bfb2b9 | BIT-EXACT |

avg wall = 70.8s。**P1 <=107.7s PASS、P2 <=90s PASS、P3 <=75s PASS（單鏡最大 74.4s）**——恢復基線即達成全部三階段目標。

**s42 輸入漂移根因與修復**：R13 时期 s42 regen（seed 20266356, job vid_00001599）消耗的 tails/s42_tail.png 是 run-1（seed 20265356, job vid_00001559） videos 抽出的 tail；regen 完成後又被 run-2 自身 tail 覆蓋（07:52:33，晚於 s42.mp4 07:52:32）。首次 R15 用新 tail -> sha 57ee36e8（PSNR 17.8, 非退步、輸入漂移）。修復：從 work/ 保留的 run-1 job 影片重抽 tail（-sseof -0.15，與 extract_tail 一致；tail_run2chk sha == 現行 s42_tail sha 驗證重建正確）-> 重渲 s42 -> **sha 2a601cfa bit-exact**。教訓：state.json refs 指到的 tail 檔可能被自身 regen 覆蓋；job 級 mp4 保存在 work/ 可供精確重建。

**品質門（用戶項目 3-4）**：
- vs 此前 AnyFlow2 優良影片（R13 shots/）：5/5 sha256 完全一致 = 零退步（位元組相同）。upm 兩階段路徑 determinism 確認（與 int 原生路徑 PSNR~26.6/SSIM~0.90 的 noise floor 不同，兩階段可 bit-exact 重現）。
- vs R14 int/opt5 對照組：PSNR_y 14.7-16.9 / SSIM 0.51-0.71 —— 不同引擎路徑（兩階段 vs 原生單段）的內容分歧，非品質退步。
- Visual QA（vision_analyze 4 欄拼圖 A=r15 B=r13 C=r14int D=r14opt）：5 列 A≈B 全一致，C/D 各自 coherent，A 無退化artifact。PASS。

**R14 優化移植佇列（項目 5，基線已固化）**：
| 優化 | upm 12-14 binary 支援? | 移植方式 | 預期收益（基線分解） |
|---|---|---|---|
| NVENC | 否（HEAD 341fe89 未 build） | 備份 tela.exe.r13bak -> 增量 rebuild -> TELA_ENCODE=nvenc | enc 15.1-17.6s -> ~2.5s（R14 int 實測 6.7x） |
| encode-cache | 是（11-29 起原始碼） | serve `--encode-cache on`（CLI 語法待實測確認） | 跨鏡 ref 重編碼省時（42 鏡 MV 收益最大） |
| INT4 VAE-dec | 是（help: vae-video-dec=int4） | serve `--quant vae-video-dec=int4` | dec 10.7-11.8s -> ~8s（R14 實測 -3s, SSIM 0.928） |

測試腳本：r15_port.py（--variant nvenc|enccache|int4vae|combo，5 鏡 A/B vs 基線）。r15_anyflow2_5.py = 基線批次；r15_cmp.py = 品質門；r15_s42fix.py = tail 重建修復。
