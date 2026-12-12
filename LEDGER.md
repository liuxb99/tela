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
| 二 | R06–R10 | DirectWork 與 Hermes 整合（實機驗證） | ⏳ |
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
- 當前：R04 ✅ PASS；進行 R05（產線/研發分支隔離+回退）
- R05 計劃：建 o87/production 分支@tag、驗證 tag↔Release 產物 SHA256 鏈、回退程序寫入 DEPLOY、必要時重打包
- 下一步：R05 → R06–R10 DirectWork 整合（實機）
- 工作目錄：D:/AI-Work/tela-wt-int（branch o87/integration）
- Release：https://github.com/liuxb99/tela/releases/tag/o87-production-v1.0
- serve 已停（taskkill）；Startup wrapper 留在 startup 資料夾（登入時自動啟動）
- _gpu 狀態_：空闲