# tela-native 審計 C區：VRAM 管理、串流/OFFLOAD、VAE 與音訊解碼

- 倉庫：tela upstream clone，commit `b193485926da2315feffa45b3698ea5909d54d0e`
- 範圍：`native/src`（core / engine / models / plan / gpu）+ `native/apps/h3` + `docs/` + `README.md`
- 標記約定：**NOT_VERIFIED** = 宣稱只見於文件/README，程式碼無對應可驗證實作或未在 Windows 上實測。
- 所有行號為本次審計當下的實際行號。

---

## C1. VRAM 預算分級（README 宣稱 6GB→96GB 可伸縮）

### 預算的來源與計算（程式碼屬實）
- 預設預算來自環境變數 `TELA_VRAM_BUDGET`，未設定即「不設預算」：`native/src/core/parse.h:113`、`native/src/engine/options.cpp:74,479`。README 宣稱的 6/8/12/16/24/48/96 GB 分級**沒有**寫死在程式碼的 tier table，只有 `apps/h3/doctor.h` 有一份分析性估算（見下）。README:39、README:94–98 的分級數字屬 **NOT_VERIFIED**（文件宣稱，租卡實測數字，未附檔內 benchmark 原始資料）。
- 有效預算 = min(當下 GPU 實際剩餘 VRAM, 使用者預算)：`native/src/engine/engine.cpp:40-53（effective_budget_bytes，内部调 cudaMemGetInfo，见 engine.cpp:40 附近 gpu_free_bytes）`。
- 常數保留：CUDA context 450 MiB、arena 安全邊際 512 MiB：`native/src/engine/engine.cpp:55-60`。
- DiT 駐留規劃：`native/src/models/dit/weights.cpp:473-520（pick_resident_blocks：每 block 212 MiB 由大到小排序、扣 450 MiB ctx 保留、512 MiB safety、預算上限 = min(device total, user budget)）`，宣告於 `native/src/models/dit/weights_internal.h:104-124`。
- 執行期還會**用即時 cudaMemGetInfo 重算**駐留深度：`native/src/models/dit/sampler.cpp:628-682（keep + arena + 512 MiB safety 必須塞進預算，commit_resident → heap.set_resident 未映射尾端 VRAM 頁，並要求 host 快照存在，否則退回全串流 keep=0）`。
- Codec（TE/VAE）常駐預算：每個常駐 slot 預留 10 GiB（text i4 5 GiB、video i4 3 GiB），DiT 預算 = budget − Σ常駐 − 512 MiB：`native/src/engine/engine.cpp:70-84（keep_budget_bytes）`；codec 只有在 `total VRAM ≥ 24 GiB（或 ≥ 20 GiB 且 text int4）且可用 ≥ 10.5 GiB` 且 host RAM 門檻（int8 需 24 GiB / int4 需 40 GiB available）才允許常駐：`native/src/engine/codecs.cpp:162-175（can_keep_resident）`。
- Host pin 預算（KV/prompt cache 常駐記憶體上限）：`min(可用 RAM − 2 GiB headroom, 0.9×總 RAM)`：`native/src/plan/cache.cu:27-35（host_pin_budget_bytes）`。

### doctor.h 的 6/8/12/16/24 GB 估算表（唯一的「tier table」）
`native/apps/h3/doctor.h:37-38,49-57（estimate_resident_blocks）`：
- `block_bytes = 212 MiB`；`ctx 保留 = 450 MiB`；`token_refiner 等非 block 部分：預算 ≤ 16 GB 視為 350 MiB（已 offload），≤ 24 GB 為 1,820 MiB`；`full_reserve（DiT 峰值 activations）：預算 ≤ 18 GB 為 3,277 MiB，否則 1,536 MiB`。
- 按公式：16 GB → eff 15,886 MiB，350 + 50×212 + 3,277 = 14,227 ≤ 15,886 → **可 50/50 blocks 全駐留**；12 GB → 36 blocks；8 GB → 17 blocks；6 GB → 7 blocks。
- 這是 doctor 的**事前估算**，實際仍受 sampler.cpp:628-682 的即時計算與 safety 邊際約束。doctor 的 RAM 門檻 8 GiB：`doctor.h:98,106-107`；6 GB VRAM 檢查：`doctor.h:210-211`。

### 16 GB 時會 offload 什麼（依程式碼邏輯推導）
- TE（text encoder）：`codecs.cpp:162-175` 讓 16 GB 卡**永不常駐** codec slot；TE i8 權重（~20 GB）留在 host（pinned 或 mmap），編碼時經 Ring 串流上傳，用完釋放 device scratch（`codecs.cpp:352-365 encode 後 release、:259-260 release_text_scratch`）。
- VAE（video/image/audio）：device scratch 由 Arena 按預算分配，非 resident 模式下用完即放（`codecs.cpp:247-256 release_transient_video_enc/audio`）。
- DiT：見上，16 GB 下 doctor 判定可全駐留；runtime 以即時 free 計算，通常 47–50/50 blocks 駐留、尾端 0–3 blocks 走 pinned host 串流。
- KV/prompt cache：pinned host、預算內（cache.cu:27-35）。

---

## C2. 「Hugepage streaming」實作真相

### hugepage（有實作，但 Windows 打折）
- 跨平台 host 大块記憶體分配：`native/src/core/os.cpp:464-491（alloc_hugepage）`：
  - Linux：`mmap` + `madvise(MADV_HUGEPAGE)`（os.cpp:480-486）— 真 hugepage。
  - **Windows：只調用 `VirtualAlloc(MEM_RESERVE|MEM_COMMIT)`，沒有 `MEM_LARGE_PAGES`**（os.cpp:466-470）→ 僅保留 2 MiB 對齊，實際仍是 4K 分頁。宣稱的「2 MiB hugepage staging」在 Windows 上不成立（TLB/掃描效率優惠沒有；好處是不需要 Linux 那套長期物理記憶體預留，fragile pinning 風險較低）。
- Pinned 註冊：`alloc_hugepage + cudaHostRegister(cudaHostRegisterPortable)`：`native/src/core/ring.cpp:20-24`；pin 前有 host RAM headroom 閘門：`native/src/core/ring.h:34-39（try_pin）`。
- `free_hugepage` 先 `cudaHostUnregister`：`os.cpp:493-501`。

### Ring 串流（真實存在，非行銷文案）
- `native/src/core/ring.h:52-68 + native/src/core/ring.cpp`：Ring = 2~N 個 staging slot（每個 = 一層/block 權重）＋**專屬 copy stream** ＋ cudaEvent 非同步交接：`prefetch()` 先 `cudaMemcpyAsync` 送前兩 slot（ring.h:66-68 註解明言雙缓冲設計），`acquire(i)` 等 event 後回傳 device 指標。確屬 cudaMemcpyAsync + 獨立 stream + 雙缓冲（實際是三重：2 slot + 當前行）。
- 三個使用點皆實測於碼：
  - DiT block 串流：`native/src/models/dit/evaluate.cpp:113-132（k_ring_slots=2 預取、acquire/release 包圍每 block）`；串流源 = VMM heap 的 host 快照（`sampler.cpp:677 Copy{.host = model.heap.host_at(...)}`）。
  - TE 編碼：`native/src/models/text/encoder.cpp:519-530（Ring 建立在 pinned/mmap Pieces 上）、:534-607（prefetch 32 層、逐層 acquire）`。
  - VAE decode：`native/src/models/vae/video/decode.cpp:1135-1179（streamed 模式 Ring 逐層上傳）`、`image_vae.cu:666-677`。
- VMM heap（streaming 的底座）：`native/src/core/heap.cu:41-57（動態載入 nvcuda.dll/libcuda.so 的 cuMemCreate/cuMemMap 驅動 API，Windows 走 nvcuda.dll:44）`、`:148-158（set_resident：尾端頁 unmap、device VA 保留）`、`:239-302（snapshot cudaMemcpyAsync D2H 到 pinned host、restore 重映射+H2D）`、`:296-306（host_at：host 快照同時當 Ring 來源）`。
- 頻寬宣稱「host→device 26.9 GB/s、省 6 秒/10 秒片」：README:323，於 Linux 資料中心卡實測；程式碼無內建 benchmark；**Windows NOT_VERIFIED**。`docs/tricks.md:24,39` 的「host 端不要碎片化（pinned 掃 6 萬頁）」與 os.cpp:72-76（Windows 用 `GetProcessHeap`、`_set_new_handler` 抗 fragmentation）呼應，屬設計意圖說明。

### mmap（屬實）
- safetensors 開啟 = 純 mmap、零拷貝：`native/src/core/safetensors.cpp:118-127（open → os::MappedFile；tensor.data 直接指向映射區，:45-58）`；Windows 實作 `CreateFileMappingW/MapViewOfFile`：`os.cpp:134-165`；Linux `mmap`：`os.cpp:184-192`。
- 但 `advise_sequential / advise_dontneed`（madvise 讀後丟頁）在 Windows 是 no-op：`os.cpp:251-268` → Linux 的「邊讀邊丟、RAM 峰值 = 2 頁」技巧（`docs/tricks.md:270`）在 Windows 失效。

---

## C3. Server 模式的模型常駐與逐出

- 啟動即建一份 engine 常駐：`native/apps/h3/serve.cpp:148-149（ServerState.engine）`、`:386-388（h3_open 於啟動時）`；渲染由 `render_mu` 序列化、同一 engine 循環重用：`serve.cpp:227-244`。
- 因此 request 之間 **DiT 常駐 blocks（VMM heap）、TE/VAE host pinned 權重、host KV/prompt cache 全部保留**；device 端 TE/VAE scratch 視 residency 釋放（`codecs.cpp:247-260,259-260,352-365`）。
- 無自動逐出；只有：
  1. `POST /free` → `h3_free_vram`：`serve.cpp:264-275`、`native/src/engine/c_api.cpp:70-72` → `engine.cpp:929-935（park_heaps：DiT heap 快照到 RAM、unmap 全部 VRAM 頁；codecs.reset() 捨棄 codec）`；
  2. 改預算/選項時被動逐出：`codecs.cpp:272-293（apply_budget：常駐 slot 超出新預算即釋放）、:327-328`。
- warm restart：restore 路徑 = VMM remap + pinned 快照 H2D（`heap.cu:296-302（restore）`）；README:323「釋放 12.69 GiB / 還原 473 ms」為 Linux 卡實測，**Windows NOT_VERIFIED**。首次 warm-up（載权重+量化校準）在 `engine.cpp:337-355（load_weights）`、W4A4 校準 `engine.cpp:353-355`。
- encode 的 prompt/sheet KV 有常駐 host LRU cache（跨 request 命中）：`engine.cpp:556-557（cache.refresh）`、`native/src/plan/cache.h:15-16`、`cache.cu:145,249（pinned 容量 = host_pin_budget_bytes）`。

---

## C4. VAE 解碼（H3 影片 VAE、Ostris 2D 影像 VAE、音訊解碼）

### 三條解碼線（engine/codecs.cpp:583-632 三分支）
1. **3D 影片 ViT decoder**（int8 或 int4）：`codecs.cpp:606-618`；static 43,835,136 B（int8）/ 29,976,064 B（int4）：`native/src/models/vae/video/decode.cpp:32-33`；36 層、layer slot 131,712,256 B；batch 上限由 **32 MiB L2** 推導 `decode.cpp:37-41`。label "ViT3DDecoder (int8/w4a4)"：`codecs.cpp:610`。
2. **Ostris 2D image VAE**（fp16、24 層、16× 空間解碼、供 16.8 MP 靜態圖）：`codecs.cpp:595-605（use_image_vae(video_t==1)）`；plan 的 device 上限 = **預算 × 3/4（最低 256 MiB）**：`native/src/models/vae/video/image_vae.cu:401-405`；resident 與否 → 常駐全部層 or Ring 2 slot 串流：`image_vae.cu:347-349,382-411,666-677`。host 權重**一律 pinned（不足直接 throw，無 mmap fallback）**：`image_vae.cu:553-559`。README:63「16.82 MP 峰值 13.8 GiB」為宣稱，**NOT_VERIFIED**（僅 README；解碼器確為预算驱动 B_max/Ring 遞降：`image_vae.cu:382-411（need_for 遞減 B_max、resident→非 resident）`）。
3. **音訊 VAE（Ref2VA audio）**：全部 host 端 fp32（`codecs.cpp:239-245（HostModel fp32 host 打包）`、`native/src/models/vae/audio/weights.cpp:24-29,205-213（std::vector<float> host + pin_weights）`）；pin 前 RAM 閘門：`audio/weights.cpp:186-190（avail 不足 throw）`；解碼時整包 H2D 進 arena、逐層 kernel 執行：`audio/decode.cu（DecoderHostModel::decode）`、scratch 計算 `audio/decode.cu:105-116`；Math 模式可選 fp32/fp16：`audio/decode.cu:321-329`；解碼後 trim 音訊到影片長度：`codecs.cpp:630-631`。音訊 latents 由 DiT sound stream 產生（`plan/make.cpp:30-37（sound_tokens）`、sound RoPE `audio/weights.cpp:149-162`）。

### Tiled / 分塊解碼選項（影片 VAE）
- 不是像素 tiling，而是「時間 chunk + 空間 MultiDiffusion window tiles」：`decode.cpp:224-320（make_decode_plan：4-token 時間粒度:44-45、8-token chunk 重疊:47）`；空間 tile 重疊混合（TileShare/collapse）：`native/src/models/vae/video/tile.cpp:34-40`、`decode.cpp:625（run_chunk_tileshare）`。
- 記憶體等級遞降（用預算實測挑选）：resident 36 層 → 縮小 batch B → **2-slot Ring 串流權重** → B=1：`decode.cpp:405-470（select_decode_choice）`、執行端 `decode.cpp:1135-1179（decode()：limit = min(預算, scratch)，測 resident 需求，不行就 streamed/B=1）`。
- 雙缓冲上傳：resident 模式下用專屬 `CopyStream + start/weights/events` 先批次上傳 36 層 weights 與 latent，再跑 kernel：`decode.cpp:922-960（upload_decode_inputs）`、`decode.cpp:1148-1151`。
- decode 前釋放 refiner/暫存：`codecs.cpp:535-539`。Windows 特定問題：解碼 kernel/CuBLAS 程式碼無 `_WIN32` 分支 → 無已知 Windows-only 解碼 bug，但 32 MiB L2 batch 假設（decode.cpp:37-41）來自 Linux 卡實測，5060 Ti 的 L2 特性 **NOT_VERIFIED**。

---

## C5. pi-H3 decoder-free DWD 架構

- DWD = DiT 端 pixel 頭（`SolH3DWDHead`）直接輸出 RGB，**跳過整個 video/image VAE 解碼**：
  - 資料結構與入口：`native/src/models/dit/dwd_head.h:13-38（DwdOutput decode(video_h, t_emb, ...)）`；kernel 群：`dwd_head.cu:60-211（dwd_norm_out_params/apply、expand_permute（pixel-shuffle）、rms_norm、block_rope、split_rms_rope_qkv、dwd_indexed_attn）`。
  - 觸發條件：`result.dwd_frames` 非空時 `codecs.cpp:588-594` 直接採用 DWD 幀、不建 video decoder；音訊照常 decode（`codecs.cpp:619-632`）。
  - 來源是 adapter 檔：`--dwd_adapter` 選項解析 `engine.cpp:133-136`；檔內若含 DiT tensors 則自動以 fold-LoRA 方式摺進 DiT 權重（`engine.cpp:205-211（effective_loras）、342-352（adapter_overlay 進 W4A4 load）`、量化輸出 `engine.cpp:937-969（quantize_checkpoint/nvfp4 export）`）。
- 「decoder-free」宣稱（README:39）：程式碼路徑屬實；其省下的 VRAM/時間數字 **NOT_VERIFIED**。

---

## C6. 權重載入（safetensors mmap、cold load、layout 預處理）

- **mmap 屬實**：所有 safetensors 經 `os::MappedFile`（Windows MapViewOfFile），tensor 直接指向映射區：`core/safetensors.cpp:118-127`、`core/safetensors.h:22-46`。
- DiT cold load：開檔 mmap → 多執行緒 pinned uploader（2×64 MiB pinned slot，4 執行緒）灌進 VMM device heap：`models/dit/weights.cpp:32-48（UploaderSlots）`、`:727-780（PinnedUploader + upload_blocks 至 heap）`；streamed 尾端 block 的拷贝即 heap 的 host 快照（`heap.cu:296-306`），供 sampler Ring 使用（`sampler.cpp:677`）。
- TE i8：可 pin 時平行拷貝進 pinned（`models/text/weights.cpp:511-539`）；pin 失敗退回 **mmap_stream**（Pieces 直接指向映射檔、Ring 來源為 pageable，Windows 上無 dontneed 回收、 cudaMemcpyAsync 對 pageable 源較慢）：`text/weights.cpp:428-473（try_mmap_stream）`、`encoder.cpp:512,626（mmap_stream 標籤）`。
- W4A16 預先打包快取（Qwen3-VL text）：`text/weights.cpp:341-344（cache 目錄 text-w4a16/）、:346-385（多執行緒讀 ckpt fingerprint、寫入 .bin）、:387-420（快取命中即整包讀入）`——layout 預處理成本一次性、之後命中快取。
- Ring staging 本身就是「layout 預處理」：權重在 host 端已按每 block/層連續打包（`evaluate.cpp:105-111 Copy 來源 = heap host 區已打包`、`decode.cpp:1100-1133 由 safetensors 逐層 pack 進 host scratch`），上傳即整塊 cudaMemcpyAsync、無 gather。
- quantization/fold 在載入時一次算完：`engine.cpp:344-351（lora::open + W4A4LoadOptions）、:937-969（NVFP4 校準導出）`。

---

## C7. Windows 差距總表

1. `os.cpp:466-470`：Windows `alloc_hugepage` **未用 MEM_LARGE_PAGES** → 「2 MiB hugepage streaming」在 Windows 僅是 2 MiB 對齊的 4K 記憶體；TLB/帶寬優惠不存在（但避開 Linux fragile-pin 問題）。
2. `os.cpp:251-268`：`advise_sequential/advise_dontneed` Windows no-op → mmap 讀完不還頁（tricks.md:270 的 Linux 技巧失效）；長篇載入後 working set 滯留。
3. Ring/pin 閘門用 `host_mem_available_bytes`：Windows 取 `GlobalMemoryStatusEx ullAvailPhys`（`os.cpp:506-522`），語義比 Linux `MemAvailable` 保守（不含 standBy 可回收部分）→ 同 64 GB 機器上 `try_pin`（ring.h:34-39）、TE pin 判定（`text/weights.cpp:55-61`）、cache pin 預算（`cache.cu:27-35`）更易退讓到 pageable/mmap_stream，串流帶寬打折（推論，未實測）。
4. 所有效能數字（26.9 GB/s、473 ms restore、12.69 GiB reclaim、13.8 GiB 16MP 峰值、6GB→96GB 分級）皆 Linux/租卡實測，**Windows NOT_VERIFIED**：README:39,54,63,307,323；docs/tricks.md:24,39,249,255,270。
5. CI：Windows 僅編譯 CPU test（`\.github/workflows/release.yml:15-23,91-101`）＋ fatbin/DLL 打包（`:143-146`）；perf-lint 僅 ubuntu（`perf-lint.yml:20`）；GPU 端到端 Windows 驗證缺位（NOT_VERIFIED）。
6. sm_120（5060 Ti）已列入 fatbin 架構表且有 CI build-gate（`native/CMakeLists.txt:44-66`），但 fatbin 執行驗證僅對 sm_100（`release.yml:72-88`）；Windows 上 WDDM 桌面佔用/TDR 行為未在任何檔中處理（無 TDR/registry 相關程式碼）。
7. `native/CMakeLists.txt:26` 要求 `CMAKE_CUDA_ARCHITECTURES` 預設 89；120a 由 launch script 傳入（`scripts/launch_windows_w4a4.ps1:53-58`）。CUDA 12.8+/VS 2022 前置：README:180,192,205。
8. `native/README.md` 完全未提 Windows 安裝路徑（僅主 README 有）。

---

## C8. 16 GB（RTX 5060 Ti 16 GB / 64 GB RAM / Windows）評估

- **DiT**：doctor 公式判定 16 GB 可 50/50 全駐留（需 14.2 GiB vs eff 15.9 GiB）；runtime 以即時 free 重算，實際常駐 47–50/50 塊、尾端走 pinned host Ring。開 `TELA_VRAM_BUDGET` 建議設 14–15 GiB，留給 WDDM 桌面佔用與 driver（程式無自動扣 WDDM 顯示佔用；cudaMemGetInfo 會反映，sampler 會自動縮 resident）。W4A8/NVFP4 量化下 DiT 降至 ~6–7 GiB，16 GB 全駐留無壓力（README:307 宣稱 24 GB 全駐留，16 GB 推論可行——量化檔產線見 `engine.cpp:937-969`）。
- **TE/VAE**：16 GB 永非常駐 codec slot（codecs.cpp:162-175）→ 每次 encode/decode 走 host→device 上傳（TE i8 ~20 GiB 全在 RAM：64 GB RAM 可全 pinned；剩 ~55 GiB 給 KV cache pinned、DiT 快照 ~10 GiB、Ring staging，cache.cu 上限 0.9×RAM=57.6 GiB，够用）。encode 每個 prompt 多一次 ~20 GiB 上傳（@ Ring，Windows 帶寬未驗證）。
- **VAE decode**：影片 720p resident 綽餘；1080p/長片有時間 chunk + Ring 遞降保護，不會 OOM（decode.cpp:405-470 以預算实测挑選）。16 MP 靜態圖：預算×3/4 ≈ 11–12 GiB cap（image_vae.cu:401-405），宣稱峰值 13.8 GiB > cap → 在 16 GB 卡會自動降 B_max/改 Ring，畫質同、速度降（PSNR/SSIM 不变是 tricks.md 設計宣稱，NOT_VERIFIED）。ImageDecoder 另需 ~13 GiB host pinned（image_vae.cu:553-559），64 GB RAM 沒問題。
- **Windows 風險**：無 MEM_LARGE_PAGES + 無 dontneed + ullAvailPhys 保守 → 串流路徑帶寬/穩定性低于 Linux 宣稱；建議實測 `doctor --json`（doctor.h 內建 resident_blocks 估算與 RAM/VRAM 檢查）與 warm/restore 計時後再定預算。
- **結論**：16 GB 跑影片任務可行且 DiT 近全駐留；瓶頸在 Windows 端 host→device 串流效能與 TE 重複上傳，而非駐留容量。

---

## NOT_VERIFIED 清單（僅文件宣稱）
- README:39 6 GB→96GB 全級別跑通、DWD 數字；README:54 6 GB tier 實測；README:63 16.82 MP/13.8 GiB；README:307 24 GB 全駐留表；README:323 26.9 GB/s、12.69 GiB、473 ms；docs/tricks.md:24,39,249,255,270,307 各實測數；Windows 上任何 GPU 端到端執行（CI 無 Windows GPU 測試）；WDDM 環境下 14+ GiB 駐留的穩定性。
