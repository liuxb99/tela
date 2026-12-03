# G — DiT Streamed-Blocks 異步預取 / Pinned / 雙緩衝現狀審計（R09 前置）

日期：2026-12-04（純讀碼审计，未改動 native/）
基準日誌：`dit_stream resident=30/50 streamed=20 ring_mib=739.2 arena_mib=3254.5 heap_mib=11156.0`
核心檔案：`native/src/core/ring.{h,cpp}`、`native/src/core/heap.{h,cu}`、`native/src/models/dit/{evaluate,sampler,weights,weights_internal}.cpp/.h`

## 0. 結論摘要

- 串流是「每個 denoise step、每個 CFG 分支、逐 block 從 host 搬 pack 進 GPU」，搬運用 `cudaMemcpyAsync`(H2D, pinned→arena slot)，在專用 non-blocking side stream 上，以 event 與 compute stream 同步，已有 2 slot（深度 1 個 block）的雙緩衝重疊。VMM map/unmap 只在 prepare 時調度常駐範圍，不做逐 block 異步 remap。
- host staging 已是 pinned（hugepage 名稱的 VirtualAlloc + `cudaHostRegisterPortable` 全模型 host 鏡像），PCIe 量估算：無 CFG 6 步 ≈ 43.3 GiB，CFG 開 ≈ 86.6 GiB。
- 現行機制在 video 尺寸（每 block 計算時間 >> 每 block 搬運時間 ~7.8 ms）下重疊率已接近 100%，PCIe 需求僅 ~5–15 GB/s（可用 ~45–55 GB/s），這正是 E1「resident 27 vs 30 sample_ms 差 <0.2 s」的原因——被搬運的 block 成本被計算完全掩蓋。剩餘改進空間集中在 copy-bound 場景（image/小 rows、resident≈0、CFG×2）、載入期 D2H 快照、以及健壯性（優先級、slot 深度、跨 evaluate 預取）。

## 1. 串流實作定位（Q1）

調用鏈：`sampler.cpp:735` 步迴圈 → `evaluate_with_capture`（`sampler.cpp:756`）與 CFG 第二分支 `evaluate(model, cfg.req, ...)`（`sampler.cpp:760`）→ `evaluate.cpp:200 run_dit_blocks`。

- **每次 evaluate 新建 Ring**：`evaluate.cpp:113-121`，`ring.emplace(model.stream_pieces, 2, b.stream_ring, stream)` —— **slots 硬編碼 2**，Ring（含 copy stream + 每 piece 2 個 event）每個 step、每個 CFG 分支重建一次（`run_cached_step` 跳過的 step 不重建也不搬，`sampler.cpp:741-743`）。
- **逐 block 搬**：`evaluate.cpp:122-136` —— block < resident 直接讀常駐 heap VA（:125）；streamed block 走 `acquire → rebase_block → run_block → release`（:128-131），`rebase_block`（:129）把 kernel 的權重指標重定位到 ring slot VA，kernel 直接從 slot 讀權重，無額外 GPU 內拷贝。
- **搬運 API**：`core/ring.cpp:79-80` —— 每 piece 一條 `cudaMemcpyAsync(slot+offset, copy.host, bytes, HostToDevice, copy_)`；來源 host 指標來自 `model.heap.host_at(block_offset)`（`sampler.cpp:677`），即 Heap 的 pinned host 鏡像。
- **Stream**：`ring.cpp:44` `cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking)`（Ring 構造時新建、解構時 `cudaStreamSynchronize(copy_)`+destroy，`ring.cpp:66-71`、`core/check.h:43-45`）。同步協議：`copied_[p]`（copy 完成）→ compute stream `cudaStreamWaitEvent`（`ring.cpp:90`）；`freed_[p]`（compute 用完）→ copy stream 等 `freed_[p-slots]` 才可覆寫 slot（`ring.cpp:77`）。**有重疊**：計算 block i 時搬 block i+1（見 §2）。
- **VMM 不是逐 block 搬運手段**：driver VMM（`heap.cu:29-110`，nvcuda.dll `cuMemCreate/Map/SetAccess/Unmap`）只在 `Heap::set_resident`（`heap.cu:239-302`）調整常駐段：先整段 D2H 快照到 pinned 鏡像（:258-261），`cudaStreamSynchronize`（:264）後逐 chunk unmap+release。串流期完全不碰 map/unmap。

## 2. 預取 / 雙緩衝現狀（Q2）

- **視窗機制**：`ring.h:58 prefetch()`＝`ring.cpp:73-83 issue()`，視窗 `issued_ < released_ + slots_`。時間線（slots=2）：
  1. `run_dit_blocks` 開頭 `prefetch()` 立即排隊 piece0、piece1 兩條 H2D（`evaluate.cpp:120`），且 copy stream 起點綁在當前 compute 隊尾的 start event（`ring.cpp:51-52`）→ 搬運最早在 embedding/modulation（`evaluate.cpp:199`）算完後開跑，**與後續 30 個 resident block 的計算重疊**。
  2. steady state：`release(p)` 記 `freed_[p]` 後 `issue()`（`ring.cpp:94-99`）→ 計算 block p 時 piece p+1 正在搬。**管線深度 = 1 個 block**（標準雙緩衝）。
  3. 瓶頸點只在「copy-bound」時顯形：每 block 暴露 `max(0, 搬運動時間 − 計算時間)`；video 模式下計算時間遠大於 ~7.8 ms 的搬運 → 幾乎零暴露（E1 實測印證）。
- **其他 side stream 使用點**（`cudaStreamCreate*` 全清單）：`core/ring.cpp:44`（DiT/VAE/文本共用 Ring）；`engine/engine.cpp:393,803,948`（主 compute stream）；`engine/codecs.cpp:157`（audio codec prompt_stream，非 DiT）；`lora/ref_branch.cu:198`（LoRA ref-branch 權重串流，同 Ring 套路）；`models/text/encoder.cpp:296`（TE 副本）；`models/vae/video/decode.cpp:62`（VAE copy stream）；`plan/cache.cu:109`（`ReuseCache`：boundary/slot 資料 side-stream 預取，`plan/cache.cu:199-224` `issue_prefetch`/`release_load(prefetch_next)`）；`plan/cache.cu:228`（`ReblockCache`：spark 注意力 key_perm 的 pinned+dev_stage 雙緩衝與 next-block 預取，`plan/cache.cu:287-298`；於 `models/dit/block.cpp:198-232` 消費）。**注意：後兩者快取的是注意力 plan/permutation 數據，不是 DiT 權重；DiT 權重串流只有 Ring 一條路。**
- **ring_mib / arena_mib 的來源與調參**：
  - `ring_mib = 2 × slot_bytes`，`slot_bytes = max(max_block 對齊 256, ref_stage/2)`（`sampler.cpp:653-655`）；739.2 MiB → 單 block pack ≈ **369.6 MiB**。slot 數 2 寫死在 `evaluate.cpp:119`；**無任何 env/參數能調 ring 大小或 slot 數**（encoder 有 `plan.ring_slots`，DiT 沒有）。
  - `arena_mib = model.arena.capacity()`（`sampler.cpp:681`）：arena 是 `cudaMalloc` 的大塊 scratch（`core/arena.cpp:60-66`），由 `slots.place_into(arena, floor)` 依峰值自動放大（`sampler.cpp:637`）。
  - 唯一相關開關是 VRAM 預算：config 鍵 `vram-budget`（`engine/options.cpp:309-311`）或 env `TELA_VRAM_BUDGET`/`H3_VRAM_BUDGET`（`parse.h:113`）→ 決定 resident（載入期 `weights.cpp pick_resident_blocks:476-495`，prepare 期 `allocate_dit_heap:658-670` 二階段）。
- **現狀重疊率估算**：video render（每 block 計算 ≳30–100 ms vs 搬運 7.8 ms）≈ **90–99% 重疊**；image/小 rows（每 block 計算 ~2–8 ms）或 resident≈0 且 CFG×2 時跌為 **0–50%**（轉為 copy-bound）。跨 step／跨 CFG 邊界目前零預取（Ring 拆建），但邊界暴露僅 ≈ embedding 等待，實測可忽略。

## 3. Host staging pinned 與 PCIe 量（Q3）

- **已 pinned**：`core/ring.cpp:16-33` `Pinned`＝`os::alloc_hugepage`（Windows 分支實為 `VirtualAlloc(PAGE_READWRITE)` 大區間，`core/os.cpp:464-489`，"hugepage" 僅命名）+ `cudaHostRegister(cudaHostRegisterPortable)`；Heap 於載入期 `reserve_host(total_logical)`（`weights_internal.h:129`）建全模型 pinned 鏡像；streamed block 的 pack 於載入時先 H2D 到 scratch stage_buf、再 D2H 寫入 pinned 鏡像 tail（`weights.cpp:464-466 finish_block`、`heap.cu:186-206 alloc_unmapped/host_mut_at`）；`set_resident` 縮 resident 前整段 D2H 快照並 `host_valid_=true`（`heap.cu:253-262`）。DiT 路徑無 pageable 退化（`pin_checked` 直接 throw，`ring.h:38-44`）。pinned 來源 → `cudaMemcpyAsync` 真異步（copy engine），無 pageable staging 同步化陷阱。
- **PCIe 量估算**（20 blocks × ≤369.6 MiB，同质估計取上限 369.6）：
  - 每次 evaluate 全 pass：20 × 369.6 MiB ≈ **7.22 GiB**；
  - 6 步、無 CFG：≈ **43.3 GiB**（PCIe5 x16 有效 ~45–55 GB/s 下純串流下限 ≈ 0.8–1.0 s）；
  - CFG 開（`sampler.cpp:758-762` 同組 streamed 權重**再搬一輪**）：≈ **86.6 GiB**；
  - 每 block 搬運動時間 ≈ 369.6 MiB / 50 GB/s ≈ **7.4–8.2 ms**；steady-state 需求帶寬 = 7.22 GiB / step 時間（~1–2 s）≈ **3.6–7.2 GB/s**（CFG 翻倍 ≈ 7–14 GB/s），僅佔可用帶寬 10–25% → 計算-bound 下全隱藏，與 E1 一致。
  - 另有載入/prepare 期一次性 D2H 快照 ~11.1 GiB（`heap.cu:260`，含常駐段，見 P4）與 resident 重算時的 H2D 回填（`heap.cu:294-299`）。

## 4. 最小可行優化 Patch 點清單（Q4）

| # | Patch 點 | 檔案:行號 | 預期收益（帶寬/延遲） | 風險/成本 |
|---|---|---|---|---|
| P1 | **Ring 生命週期拉出 evaluate**：單一 Ring 跨 step、跨 CFG 分支復用，`release` 最後 piece 後立即為下一 pass 重新 `issue()`（視窗自然續灌） | `evaluate.cpp:113-121`（Ring 局部變量）＋ `sampler.cpp:735-768`（步迴圈/CFG）；`core/ring.cpp` 無需改（已參數化），需在 `Buffers/Model` 掛持久 Ring 並改 `stream_pieces` 的 piece 索引為環狀續接 | 消除每次 evaluate 重建 1 stream + 40 event 及拆建時的 `cudaStreamSynchronize` 排空（`ring.cpp:66-71`）；跨 step/CFG 邊界把 copy 排隊提前一個 resident 段；video 模式省 ~0.05–0.2 s/6 步，copy-bound 模式消除每邊界 1 個 copy 延遲（~8–16 ms × 邊界數） | 低；ring 對 piece 序列假設需改為 circular（`ring.cpp:73-83` 的 `issued_` 單調計數要 modulo pieces） |
| P2 | **slot 數 2 → 預算自適應 3–4**（雙緩衝→三/四緩衝） | `evaluate.cpp:119` 的字面量 `2`；ring 位由 `sampler.cpp:653-655` 的 `ring_bytes` 同步放大（每多 1 slot ≈ +369.6 MiB VRAM ≈ 少 1 個 resident block） | 管線深度 2–3 個 block：吸收 copy 突发/驅動調度抖動/降頻，把 copy-bound 臨界（計算≈搬運）附近的重疊率從 ~50% 拉到 ~90%+；對 video 無收益（已滿重疊） | 低；VRAM 換算需餵回 resident 決策（`sampler.cpp:658-662` 已按 arena peak 自動循環，天然兼容） |
| P3 | **CFG 分支 block 內交錯**：block 迴圈內先跑 cond 再跑 uncond 共用同一 slot 內容（或讓 piece 在兩分支間保持有效），同組 streamed pack 每步只搬一輪 | `sampler.cpp:747-765`（`CfgSwapGuard` 兩段 evaluate）＋ `evaluate.cpp:122-136`（run_dit_blocks 內加 branch 維度）；配合 P2 用 3–4 slots 讓 cond 用過的 piece 延後 release 給 uncond 續用 | **PCIe 流量直接減半**：86.6→43.3 GiB/6 步；copy-bound 場景省 ~0.8–1.7 s；compute-bound 場景省帶寬/發熱與 PCIe 佔用（對 DRAM 能耗亦有利） | 中：需處理 CFG 兩分支的 buffers/plan 狀態切換目前整 pass 級（CfgSwapGuard），要拆到 block 級 |
| P4 | **`set_resident` 快照只拷 tail**：縮 resident 時只 D2H `[target_mapped, mapped)` 尾段，常駐段鏡像可省略/標記局部有效 | `heap.cu:253-262`（快照整段 `min(mapped,used)`）；注意 `host_at` 的 `host_valid_` 全域閘（`heap.cu:227-231`）與 restore 回填只吃 tail（`heap.cu:294-299`）語義相合 | 省 ~4–5 GiB D2H ≈ 0.1–0.2 s **每次 prepare/budget 調整**；對 E 系列 resident 掃描實驗與 warm 載入直接提速；不影響 sample_ms | 中：`host_valid_` 要改成 offset-range 有效位，防止 restore/再縮時誤讀鏡像常駐段 |
| P5 | **copy stream 給高優先級** | `ring.cpp:44` `cudaStreamCreateWithFlags` → 加 `cudaStreamCreateWithPriority`（highest busy）後建流 | 防止 copy 隊列排在深 compute 佇列之後被調度延後，削平 copy-bound 尾延遲；零 VRAM 成本 | 低；GeForce Windows 調度器下優先級流可用 |
| P6 | （可選）**piece 內分段 copy**：一條大 copy 拆 2–4 段、`copied_` 細化為分段 event，`acquire` 只等首段即可開始 kernel 前半讀取 | `ring.cpp:77-81`（issue 逐 Copy）、`ring.h:57-60` | 讓 freed→下一 slot copy 的依賴提前 ~1/2 block 啟動，需求曲線平滑；收益 ~1–4 ms/邊界，複雜度中 | 低收益場景多，列為備選 |
| P7 | （已完成，勿再做）staging pinned 化 | `ring.cpp:16-33`、`heap.cu:148-163`、`sampler.cpp:677` | 已是 pinned hugepage-style + `cudaHostRegisterPortable`，無需動 | — |

**SM120 / GeForce 驅動限制（patch 設計約束）**：
1. `cuMemMap/cuMemUnmap/cuMemSetAccess` 為 host 同步、非 stream 序（`heap.cu:93-110`）；unmap 前裝置必須靜默（現碼已 `cudaStreamSynchronize`/`cudaDeviceSynchronize`，`heap.cu:115,264`）。→ **「逐 block VMM remap 串流」在 GeForce 上每步會插入 pipeline drain，不可作為預取載體**；現行 memcpy-to-premapped-slot 才是正確形態。`cuMemPrefetchAsync` 僅适用 UVM，不適用於 VMM handle。
2. `cudaMemcpyAsync` 來源一旦 pageable 即退化為同步 staging 拷貝（隱性 serialization）→ pinned 鏡像不可回退；`cudaHostRegisterPortable` 在 GeForce 無 memlock 上限問題，註冊 ~19 GiB OK，但佔用等量不可分頁 RAM（32 GB 主機上 ~19 GiB 鏡像是 RAM 側硬成本）。
3. Windows Blackwell 驅動（MCDM）下 non-blocking 旁路流與計算併發可用，但 copy engine 可能與 kernel 佇列競爭調度 → P5 優先級有意義；GeForce 無 MPS（不影響本題）。
4. `cudaAccessPolicyWindow`/persisting-L2 carveout 在 GeForce 支援不完整（Turing 起有 read-only hint，但 carveout 效果與資料中心卡不同）→ 想靠 L2 常駐 resident 權重省 DRAM 讀屬不確定收益，不建议列 R09 範圍。
5. 單條 pinned H2D 即可打滿 copy-engine→PCIe 飽和（GeForce 通常單 engine 即滿 x16），故 P6 分段不增加帶寬、只改善依賴时序。

## 5. 對 E1 結果的解釋與 R09 假設

- E1（resident 27/50 vs 30/50，sample_ms 差 <0.2 s）＝ compute-bound 下 3 個 block 的搬運（+1.1 GiB/步，+6.5 GiB/6 步）全數藏進計算：每步 PCIe 需求僅升 ~1 GB/s，遠低於可用帶寬。**現行雙緩衝在 video 路徑已接近最優，R09 若只在 video 上調 ring/prefetch，預期收益 <1%。**
- R09 可驗證的高收益假設（按預期效果排序）：
  1. P3（CFG 流量減半）＋ copy-bound 場景（image render、`vram-budget` 壓到 resident≤10）：PCIe 帶寬與能耗可測、sample_ms 在 copy-bound 下可測。
  2. P2＋P1 在 image/小 rows：把每邊界 1-block copy stall（~8–16 ms × 12）與 copy-bound 暴露（可達每步數百 ms）壓掉。
  3. P4 縮短 warm/budget-掃描實驗的 prepare 時間（E 系列跑 resident 掃描時每次省 ~0.15 s＋釋放 4–5 GiB pinned RAM 壓力）。
- 驗收指標建議：每步 `perf::state()` 加計 streamed H2D 字節/步與 copy stream busy 比例（`core/perf.cpp` 已有 state 框架），並用 `cudaEventElapsedTime` 對 `copied_` 首尾打點，直接量化「重疊率 = 1 − exposed_copy/total_copy」，避免再用 sample_ms 間接推斷。

## 附：關鍵代碼行索引速查

- Ring 協議：`core/ring.cpp:35-99`（構造/start event :51-52；issue 視窗 :73-83；acquire 等待 :85-92；release 續灌 :94-99；拆建 :66-71）
- Ring 消費端（DiT）：`models/dit/evaluate.cpp:113-136`（slots=2 在 :119；rebase 進 slot :129）
- 每步兩分支調用：`models/dit/sampler.cpp:735-768`（step 計時 `result.step_ms` :737-766）
- ring/arena 定尺寸：`models/dit/sampler.cpp:649-682`（slot_bytes :653、ring=2×slot :654、resident 選擇 :658-662、host_at 來源 :677）
- pinned 鏡像：`core/ring.h:20-44`、`core/ring.cpp:16-33`、`core/heap.cu:148-163,227-237`、`core/os.cpp:464-499`
- VMM 常駐調整：`core/heap.cu:93-123,239-306`；載入期 staged tail：`models/dit/weights_internal.h:44-51,122-133`、`models/dit/weights.cpp:459-469`
- 其他 side streams：`lora/ref_branch.cu:198,225-228`、`plan/cache.cu:107-224(ReuseCache),226-298(ReblockCache)`（消費：`models/dit/block.cpp:198-232`）、`models/text/encoder.cpp:296,560-578`、`models/vae/video/decode.cpp:62,1124-1159`
- 預算開關：`engine/options.cpp:309-311,479`、`core/parse.h:113`（`TELA_VRAM_BUDGET`/`H3_VRAM_BUDGET`）
