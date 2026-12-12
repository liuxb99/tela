# O87 tela AnyFlow2 — 部署說明（v1.0 production）

## 套件內容
- `bin/tela.exe` — 原生 C++/CUDA 引擎（SM89，整合 build 177/177，SHA256 見 SHA256SUMS.txt）
- `config/o87.env.example` — 環境設定模板（模型路徑、spill、preset）
- `scripts/o87_batch/` — 批次產線（orchestrator + GPU 互斥 + shots json；resume/retry 內建）
- `scripts/o87_bench/` — QA 量測 harness（T1/T2/T3 + determinism）
- `docs/` — 正式文件（PORT_MANIFEST / ACCEPTANCE / PRODUCTION / SERVE_API / SERVE_LIVE / QA / LOWVRAM）
- `MODELS.md` — 模型清單與來源（98GB，另行下載，不含於本套件）

## 前置需求（目标機）
1. Windows 10/11 x64，NVIDIA GPU（SM89 已驗證；其他 SM 需重建）
2. CUDA 13.x runtime — PATH 須含 `...\CUDA\v13.3\bin` **及 `bin\x64`**（`cublasLt64_13.dll` 在 bin\x64；CUDA 安裝器預設會加入，精簡環境需自查）
3. Microsoft VC++ 2022 redist（VS18 工具鏈產物；MSVCP140/VCRUNTIME140 於 System32）
4. ffmpeg / ffprobe 在 PATH（WinGet alias 已驗證可用）
5. 模型 98GB 就緒於 `D:/AI-Work/tela/models`（或改 o87.env 指定位徑），清單見 MODELS.md
6. Python 3.x（僅批次/QA 腳本需要；引擎本身純原生）

## 安裝
1. 解壓到任意目錄（建議 D:，C: 僅約 24GB 可用）
2. 複製 `config/o87.env.example` 為 `.env` 並修正路徑（TELA_MODELS、spill_dir）
3. 驗證：
   ```
   bin\tela.exe doctor
   ```
    expectations：GPU sm_89 supported、模型全識別、ffmpeg ok、EXIT=0
4. 煙霧測試（約 45s）：
   ```
   set TELA_MODELS=D:\AI-Work\tela\models
   bin\tela.exe render --preset anyflow2-ref2va --quant dit=int8 --quant text=int8 --ref <png> --audio generate --size 480x256 --frames 33 --seed 42 -o smoke.mp4 --spill-dir D:\AI-Work\tela\spill
   ```

## 正式產線指令（固定規格 1344×768×124f+audio+MP4）
```
bin\tela.exe render --preset anyflow2-ref2va --quant dit=int8 --quant text=int8 ^
  --ref <ref.png> --audio generate --size 1344x768 --frames 124 --seed <n> ^
  --spill-dir D:\AI-Work\tela\spill -o out.mp4
```
- 暖機 e2e ~179–213s；冷啟動（session 首鏡）~489s 屬設計行為（page cache/TE 載入）
- 確定性複測：加 `--vram-budget 5gb` 並獨佔 GPU → 同 seed 位元組級一致
- INT4 加速備援（品質未經正式驗收，不得取代 INT8 正式棧）：
  `--checkpoint minimax-h3-ref2va-int4.safetensors --quant dit=w4a8`（不加 text 覆蓋）

## 原生 wrapper（推荐入口）
`scripts\o87_batch\o87.cmd` — 自動設 TELA_MODELS/TELA_SPILL_DIR 預設值並轉傳參數（repo 與套件兩種佈局皆適用）：
```
scripts\o87_batch\o87.cmd doctor
scripts\o87_batch\o87.cmd render --preset anyflow2-ref2va ...
scripts\o87_batch\o87.cmd serve --port 18765
```
已實測：精簡環境（僅 System32+CUDA bin/bin\x64+WinGet Links）、任意 cwd 下 doctor exit 0；wrapper 自動將 spill 指向 D:（避免 C: 唯讀預設路徑）。

## 開機自動啟動（R04 已驗證）
- Startup 資料夾 wrapper：`%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup\O87TelaServe.cmd` → 最小化啟動 `scripts\o87_batch\o87_serve.cmd`（TELA_MODELS/TELA_SPILL_DIR 預設、log 至 `h3-speed-o87\serve_logs\serve.log`、port 18765、preset anyflow2-ref2va.txt）。
- 排程工作 `O87TelaServe`（ONSTART/ONLOGON 版本）需系統管理員建立；本機帳號非 admin → 以 Startup 資料夾替代（實測可用）。
- 手動停止：`taskkill /F /IM tela.exe`。serve 常駐約 5.8GB VRAM；批次任務由 GPU mutex 自動讓路。
- 實測：cold ready 24.2s；POST /v1/videos 480×256×33f → 202 queued → completed 25.9s（DiT 16.7s）→ /content 下載 562,770 B，ffprobe 驗證 39f+audio。

## 回退機制（R05）
- **產線/研發隔離**：`o87/production` 分支钉死在 `o87-production-v1.0`（f1d6a38）；研發一律在 `o87/integration`。升版程序：integration 驗收 → merge 入 o87/production → 新 tag `o87-production-vX` → 重打包 → release。
- **SHA256 鏈已驗證**：Release zip `bin/tela.exe` = worktree build = tag 產物 `25b39118…ef466515`；`D:\AI-Work\o87-release\good\` 存放同值備援二進位+SHA256.txt。
- **一鍵回退**：`scripts\o87_batch\o87_rollback.cmd [目標tela.exe路徑]` — 從 good/ 還原並 certutil 雜湊比對（實測： corrupt 目標還原後 exit 0、雜湅一致）。
- **程式碼回退**：`git checkout o87/production`（或 `git reset --hard o87-production-v1.0`）；套件回退＝重新解壓 release zip。

## 批次 / HTTP API
- 批次：`python scripts\o87_batch\o87_batch.py --shots scripts\o87_batch\shots_10.json`
- HTTP：`bin\tela.exe serve`（慣例 port 18765；preset 採 server-side 指定，HTTP options[] 白名單不含 preset）
- GPU 互斥：lock 檔 + nvidia-smi 雙訊號（util>20% 或 VRAM>1500MiB 視為忙碌）；跨機請接 Strata mutex

## 回退
- 正式基準 tag：`o87-production-v1.0`（commit f1d6a38）
- 更新失敗回退：重新解壓本套件或以 tag checkout 重建；SHA256 核對 bin/tela.exe