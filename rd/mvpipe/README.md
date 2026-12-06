# mvpipe — R07/R15 舞蹈窗口 MV 单一入口

`mvpipe.py` 是整条产线的唯一入口：环境自检 → 窗口产线（cut/mocap/json/guide/tela）→ 拼片+原声 → QC。
它**不 import** 任何既有脚本的内部函数，全部用 `subprocess` 调用，所以各阶段脚本可以独立演进。

- 入口：`D:\AI-Design\tela-native\rd\mvpipe\mvpipe.py`
- 依赖：Python 3.10+（只用标准库；产线阶段脚本用 `D:\AI-Design\mocap\env\Scripts\python.exe`）、ffmpeg/ffprobe、Blender、gvhmr、h3 serve、gpu_sched
- 写入范围：只写 `rd\mvpipe\`（runs/、日志）；阶段脚本自己的产物仍写 `rd\r14\`、`rd\r13\qc\`
- 退出码：`0` 成功（含 qc SKIP）；`2` 失败（参数/环境/阶段失败/缺 clip/verify FAIL）

> **R15 新增**：`guide` 子命令（mannequin / GLB 双后端）、profile 驱动（`profiles\<name>.json`，
> 代码内零角色字串）、`run --backend/--guide-dir` 两段式注入。完整说明、实测数字与复现命令见
> [`R15_MODES.md`](R15_MODES.md)。

## 三个典型用法

### 1) 只渲一支（单窗口，最快验证）

```bat
cd D:\AI-Design\tela-native\rd\mvpipe
python mvpipe.py run --t0 89.0 --windows 1 --tag t01
python mvpipe.py doctor
```

`run` 会调用 `mocap\r14_window_batch.py`，依次跑 cut → mocap(gvhmr) → json → guide(blender) → tela(h3 serve)。
每窗固定 124 帧 / 24fps / 1344×768 / cfg 1.0 / steps 6；结束时打印每窗耗时与 probe。
相同 tag 再跑会自动 resume（已完成的阶段跳过）；只想重跑某一阶段用 `--from-stage`。

### 2) 三支连续出一支 MV（run + assemble + qc 一条龙）

```bat
python mvpipe.py all --t0 89.0 --windows 3 --tag w04
```

等价于：

```bat
python mvpipe.py run     --t0 89.0 --windows 3 --tag w04
python mvpipe.py assemble --tag w04 --out r14\mv_w04.mp4
python mvpipe.py qc      --tag w04
```

`assemble` 读取 `rd\r14\windows_w04.json`，按窗口 t 顺序调用
`r13\mv\mv_assemble_windows.py`（音轨取原片对应区段、逐窗口拼接、有 jump 时输出剪接点），
再跑 `mv_verify` 的 21 项检查。要求每窗 **124 帧 / 1344×768 / 24fps / 有音轨**；缺 clip 时逐条列出
「缺 N 个 clip」并 exit 2，不会崩、不会生成半成品。

### 3) 只重跑 tela（前面阶段已完成）

```bat
python mvpipe.py run --tag w04 --from-stage tela
```

或只跑到 guide：

```bat
python mvpipe.py run --tag w04 --until-stage guide
```

`run` 的 `--t0/--windows` 会与 state 里已有窗口对齐检查；只续跑时可不传 `--t0`（沿用 state）。

## 子命令与参数

### `doctor`

逐项检查（**19 项**）：python 环境、Blender、ffmpeg/ffprobe、gvhmr、h3 serve `/health`（ok/ready/renders/vram_free_mb）、
GPU 锁（gpu_sched status）、**profile（sheet/costume anchor/source 齐全）**、**guide backend mannequin**、
**guide backend glb（validator + GLB 扫描）**、角色设定图、原片、`r11\manifest.json`、两个被调脚本、QC 目录、磁盘空间。
每项 PASS/FAIL 并给修法；`--json` 输出机器可读。

### `profile`（R15/R11 新增）

```bat
python mvpipe.py profile --check jiuwei_r15
python mvpipe.py profile --check baosi_r14 --json
python mvpipe.py profile          # 列出 profiles/ 下全部
```

只读校验一个角色 profile：schema/name、sheet、`costume_anchor`（**允许 null**）、
prompt/prompt_neg（必须含锁定服装的负向词）、geometry（1344x768/124f/24fps/cfg1.0/steps6）、
seed_policy、source 探测（帧数/时长/音轨）、`dance_blocks` 窗口覆盖、两种 guide backend、
与冻结 batch 的 run 兼容性。exit 0 = 无 FAIL（WARN 允许）。

实测：`jiuwei_r15` 13 PASS / 1 WARN / 0 FAIL（WARN = batch 仍硬编码 R14 的 source/sheet）；
`baosi_r14` 14 PASS / 0 WARN / 0 FAIL。字段/规则详见 `R15_MODES.md` 第 2 节与第 8 节。

`doctor` 在 profiles/ 有多个时默认把“必须 --profile”报为正常状态（14/14 PASS）；
`doctor --profile <name>` 才是 19 项细查。

### `guide`（R15 新增）

```bat
python mvpipe.py guide --motion r14/windows/wA/w301/motion.json --tag selftest_301 --engine cycles
python mvpipe.py guide --backend glb --glb h3d/output/baosi_hull3.glb --json
python mvpipe.py guide --profile baosi_r14 --backend glb --glb mocap/out_shot01/baosi_skinned.glb ^
  --motion r14/windows/wA/w301/motion.json --shot 301 --tag r07_glb --engine cycles --samples 12
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--backend` | profile 的 `default_backend`（mannequin） | `mannequin`（Blender 程序化人体）/ `glb`（校验后真渲染，或配 `--guide-dir` 注入） |
| `--motion` | — | 两个 backend 都必填（glb 渲染器需要动作数据）；相对路径按 **rd** 解析 |
| `--glb` | 扫描 profile 候选目录 | glb 后端：显式指定要校验/渲染的 GLB |
| `--shot/--idx` | 从 motion 路径推断（如 w301→301） | 帧号/命名用 |
| `--out` | `mvpipe/runs/guide/<tag>` | 输出目录（相对 rd，必须在 rd 内） |
| `--tag` | `guide` | 文件名后缀与 manifest 标签 |
| `--res/--frames` | profile 几何（1344x768/124） | |
| `--engine` | mannequin 取 profile（workbench）；glb 默认 **cycles** | `workbench`（吃 GPU）/ `cycles`（CPU，无 GPU 验收用） |
| `--samples` | glb：profile `guide.glb.samples`（12） | cycles 采样数；R07 对比请固定 12 |
| `--mode` | retarget | glb：`retarget`（套目标 motion）或 `baked`（播 GLB 自带动画） |
| `--only` | — | glb：只渲部分帧（1-based，如 `1,20,40`），调试用，不产出 124f mp4 |
| `--profile` | 自动解析 | 指定 `profiles\<name>.json` |

成功后写 `runs\<tag>\guide_<idx>_<backend>.json`（motion/guide sha256、probe、command、wall_s、metrics）。
GLB 未绑定 → `error_code=glb_validation_failed`、exit 2 并逐条印原因；渲染器缺失 →
`error_code=glb_renderer_not_attached`、exit 2。**GLB 渲染器实测品质极差（r09 fallback 权重，6/6 抽样帧碎裂），
R07 不建议用 GLB guide——完整实测/结论见 `R15_GLB.md`。** 详见 `R15_MODES.md`。

参数：无（`--json` 全局）。

### `run`

| 参数 | 默认 | 说明 |
|---|---|---|
| `--source` | `D:\AI-Design\mp4\oda\repro-spider-20261119\source.mp4` | 原片；必须与 `r14_window_batch.py` 内硬编码 SRC 一致（不一致直接报错，不会跑错片） |
| `--sheet` | `rd\r11\shots\01_job-1795756465806436\ref.jpg` | 三视图角色图；必须与 batch 内硬编码 SHEET 一致 |
| `--t0` | 必填（续跑可省） | 首窗在原片时间轴的秒数，如 `89.0` |
| `--windows` | 3 | 窗口数量；窗口 `t_k = t0 + k*124/24`（精确连续 5.166667s） |
| `--tag` | 必填 | 批次标签，如 `w04`；state 文件 `rd\r14\windows_<tag>.json` |
| `--start-idx` | state 首个 idx 或 101 | 窗口编号起始 |
| `--frames` / `--size` | 124 / `1344x768` | 每窗帧数与尺寸（与产线契约一致，不建议改） |
| `--from-stage` | `cut` | `cut,mocap,json,guide,tela` |
| `--until-stage` | `tela` | 同上 |
| `--no-lock` | 关 | 不接管 gpu_sched 锁（外部已持有 GPU 时用） |
| `--dry-run` | 关 | 只打印各窗文件存在情况，不渲染 |
| `--profile` | 自动解析 | R15：角色 profile（`profiles\<name>.json`） |
| `--backend` | `mannequin` | R15：`mannequin` 现场渲染 / `glb` 用外部 guide（需配 `--guide-dir`） |
| `--guide-dir` | — | R15：两段式注入目录：`guide_shot<idx:02d>_<tag>.mp4`；先 batch 到 json、注入 guide、再 tela |
| `--timeout` | 14400s | 整批超时 |

### `assemble`

| 参数 | 默认 | 说明 |
|---|---|---|
| `--tag` | 必填 | 读 `rd\r14\windows_<tag>.json` |
| `--out` | `r14\mv_<tag>.mp4` | 输出文件（相对 rd） |
| `--windows` | — | 可选：直接给 windows json（跳过 state；json 内含 `src`/`clips[{t,clip}]`） |
| `--source` | state.src | 原片（默认 batch 硬编码 SRC） |
| `--frames/--fps/--width/--height` | 124/24/1344/768 | 与窗口契约一致 |
| `--require-contiguous` | 关 | 要求窗口精确连续（5.166667s ± 0.5 帧），否则 exit 2 |
| `--allow-gaps` | 关 | 允许间距不等（有意跳跃） |
| `--mark-gaps-cut` | 关 | 给有 gap 的段标 `cut=true`（报告里记为有意剪接点） |
| `--no-verify` | 关 | 只拼片不跑 21 项 verify |
| `--timeout` | 1800s | |

成功时打印 `verify: PASS 21/21 checks`、总帧数、视频/音频时长、A/V delta、音源相关性、剪接点数量，
并输出 `rd\mvpipe\runs\<tag>\assemble_report.json`。**verify FAIL 时 exit 2。**

### `qc`

| 参数 | 默认 | 说明 |
|---|---|---|
| `--tag` | 必填 | 按 `qc_<tag>.py` / `*_<tag>_qc.py` 在 `rd\r13\qc\` 找入口 |
| `--script` | — | 显式指定 QC 脚本（相对 rd 或绝对路径） |
| `--mode` | `windows` | 传给支持 `--mode` 的脚本（`selftest`/`windows`） |
| `--timeout` | 1800s | |

无该 tag 的 QC 入口、或该 tag 还没有 tela 渲染时打印 `SKIP` 并 exit 0（避免用空数据覆盖 QC 报告）。

### `all`

= `run` + `assemble` + `qc`；任一步失败立即停并 exit 2，已完成阶段与 state 保留，可 `run --from-stage ...` 续跑。
参数为 `run` 与 `assemble` 的并集，另加 `--no-qc`、`--out`。

## 输出与 resume

- 批次 state：`rd\r14\windows_<tag>.json`（每个窗口的 `stages`），`run` 据此跳过已完成阶段。
- 窗口产物：`rd\r14\windows\<tag>\<wNNN>\{clip.mp4, gvhmr\, motion.json, guide_shot<idx>_<tag>.mp4, window.wav, tela_<wNNN>_<tag>.mp4}`
- mvpipe 自己的：`rd\mvpipe\runs\<tag>\{*.log, windows_<tag>_build.json, assemble_manifest.json, assemble_report.json, <out>.mp4}`

## 已知限制

1. `r14_window_batch.py` 硬编码原片 `source.mp4`、角色图 `ref.jpg`、prompt（红金长裙）、cfg 1.0、steps 6、seed 规则；`mvpipe run --source/--sheet` 只是**校验一致**，不能改片。要换片得改 batch（或后续给它加参数）。
2. `tela` 阶段依赖本机 `h3 serve`（`http://127.0.0.1:8765`）且需要 GPU；`doctor` 的 health `ok=true` 即 PASS，`vram_free_mb` 很低只是提示，不一定失败。
3. 产线用 gpu_sched 串行化；同一 tag 不要并行跑两个 `run`。`--no-lock` 仅在外部已持锁时用。
4. `qc` 目前只有 tag 专用脚本（如 `r13\qc\r04_w04_qc.py`，`--mode windows`）；没有通用 `--tag` QC，新 tag 需先写 `qc_<tag>.py`。
5. `assemble` 严格要求每窗 124 帧 / 1344×768 / 24fps / 带音轨；几何不符会列出并 exit 2。窗口间距默认按精确连续校验（`5.166667s ± 0.5 帧`），有意跳跃请用 `--allow-gaps --mark-gaps-cut`（或 json 里标 `cut:true`）。
6. A/V 验收容差 1 帧；AAC 编码会带来 ~0.5–1ms 的时长量化，属正常。
7. 路径为 Windows 风格；`mvpipe.py` 只写 `rd\mvpipe\`，不会改 `mocap\`、`r13\mv\`、`r14\` 的既有文件（阶段脚本按各自契约写自己的目录）。
8. **R15：GLB 蒙皮渲染器未接**（profile `guide.glb.renderer=null`）：`--backend glb` 只能校验并 gate，或配 `--guide-dir` 注入外部渲染好的 guide；`r13_guide_render.py` 是已知损坏的旧路径。
9. **R15：profile 只解决 mvpipe 侧**。`r14_window_batch.py` 仍冻结硬编码 sheet/source/prompt/seed/几何；`run --source/--sheet` 只校验一致性，不一致直接报错。换角色/换片需要 batch 接 profile。
10. **R15：`--engine workbench` 会占 GPU**；无 GPU 环境用 `--engine cycles`（CPU，约 6.3s/帧，124 帧约 13 分钟）。
11. **R15/R11：第二来源不是原始素材**。chang_e 是先前交付的成片（含硬切/字幕/调色），实测 1344×768/24fps/4826 帧/201.083333s；
    镜头长 121 帧（5.041667s）< 124 帧窗口，任何窗口都会带相邻镜头 3 帧。strict `full_body` 几乎全 0（及地长裙遮踝），
    选窗只能按 present/span + 视觉舞蹈动作（推荐 t0=110.916667，次选 55.458333/40.333333）。
12. **R15/R11：`run` 端到端对第二角色尚未验证**——batch 仍硬编码 R14 的 SRC/SHEET/ANCHOR/PROMPT，需 Lead 在 `rd\mocap\*.py` 接 profile；
    `profile --check` 会把这处标 WARN。mocap/tela 本身需要 GPU，本次全程未启动。

## 实测参考（R15/R11 第二角色，CPU only）

- `profile --check jiuwei_r15`：**13 PASS / 1 WARN / 0 FAIL**，exit 0（WARN = batch 硬编码 R14 source/sheet）；JSON `runs\survey_chang_e\profile_check_jiuwei.json`。
- `profile --check baosi_r14`：14 PASS / 0 WARN / 0 FAIL（回归）。
- `doctor`（profiles/ 两个）：14/14 PASS（profile 行说明“多角色正常，需 --profile”）；`doctor --profile jiuwei_r15`：19/19 PASS（anchor=null 行 PASS）。
- 第二来源 ffprobe：1344×768 / 24fps / 4826 帧 / 201.083333s / AAC 96000Hz 2ch / 116,537,322 B；40 镜头、硬切 121 帧网格。
- body_valid：7 候选 + 40 镜头全扫；strict full_body 最高 0.226（t=65.541667），推荐窗 110.916667（present 1.000/span 0.451）、55.458333（0.976/0.799）、40.333333（0.968/0.463）。
- 证据：`runs\survey_chang_e\grid.png`、`shots.png`、`sweep_rates.txt`、`cand_*\body_valid.json`。

## 实测参考（R07 验收时）

- `doctor`：15/15 PASS（python 3.11.15、Blender 5.2.0 LTS、ffmpeg/ffprobe 8.1.2、gvhmr、h3 health ok/ready、GPU 锁、sheet/source/manifest、两脚本、QC 目录、磁盘）。
- `assemble --tag w04`（w202/w203 尚无 tela）：打印「缺 2 个 clip（共 3 个窗口）」+ 每窗期望路径 + 修法，exit 2，未生成 `r14\mv_w04.mp4`。
- 单窗全链路自测（`runs\selftest_single.json` → `runs\selftest\mv_single.mp4`）：124 帧、5.166667s、A/V −0.000667s、音源 corr 0.999567、剪接点 0、**PASS 21/21**，exit 0。

## 实测参考（R15 验收时）

- `doctor`：**19/19 PASS**（新增 profile / sheet / costume anchor / source / guide backend mannequin / guide backend glb 六项；GLB 扫描 58 个、已绑定 1 个）。
- `guide --motion r14/windows/wA/w301/motion.json --tag selftest_301 --engine cycles`：
  **PASS** 1344×768 / 124 帧 / 5.166667s / 24.00fps，738,012 B，sha256 `b022e024…`，
  wall **787.0s**（cycles CPU，未用 GPU；R14 workbench GPU 参考 15.7s），manifest `runs\selftest_301\guide_301_mannequin.json`。
- `guide --backend glb --glb h3d/output/baosi_hull3.glb`：exit 2、`glb_validation_failed`，4 条原因（skins=0 / joints=0 / 无 JOINTS_0+WEIGHTS_0 / 无 skinned node）。
- `guide --backend glb --glb mocap/out_shot01/baosi_skinned.glb`：validator PASS（skins=1/joints=22/skinned_meshes=1），但 exit 2、`glb_renderer_not_attached`。
- 注入守衛单测：同内容重复注入 `copied=False`；不同内容拒覆盖（RuntimeError）；5 帧假 guide 预检失败；`--backend glb` 缺 `--guide-dir` 早失败（exit 2，state/run 目录不建）。
