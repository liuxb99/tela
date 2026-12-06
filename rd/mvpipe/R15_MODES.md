# R15 — guide 双后端与 profile 驱动（mvpipe 1.2，含 R11 第二角色）

本文件是 R15（R01+R10+R11）的交付说明：**一个入口** `mvpipe.py` 同时支持
「程序化 mannequin guide（快、无需 GPU）」與「GLB guide（渲染器已接；實測品質不可用，見 `R15_GLB.md`）」，
角色/服装/种子/几何等全部由 `profiles\<name>.json` 提供，`mvpipe.py` 内**没有角色专属字串**。
R11 的第二角色（九尾妖姬·魅焰版）与第二支舞蹈来源（chang_e）见第 8 节。

- 冻结基线：`r14-frozen`（commit `855b390`）；`rd\mocap\r14_window_batch.py`、`rd\r14\windows\` 只读。
- 写入范围：只写 `rd\mvpipe\`（本文件、profiles、runs）；不改 `rd\mocap\*.py`、`rd\r14\` 冻结产物、`rd\r13\*`。
- 依赖：Python 3.10+ 标准库；Blender 5.2（mannequin）、ffmpeg/ffprobe、htp serve（tela）。

## 1. 文件

| 文件 | 作用 |
|---|---|
| `mvpipe.py` | 唯一入口（`doctor / profile / guide / run / assemble / qc / all`），版本 1.2 |
| `profiles\baosi_r14.json` | 角色 profile：sheet、costume anchor、prompt/negative、seed 规则、几何、source、guide 后端配置、舞蹈段落 |
| `profiles\jiuwei_r15.json` | R11 第二角色 profile：紫金长裙 prompt、`costume_anchor=null`、second source=chang_e、实测舞蹈段 |
| `guide_backends.py` | profile 解析、seed、ffprobe、GLB 扫描、mannequin 命令组装（只依赖标准库 + `glb_validate`） |
| `glb_validate.py` | GLB 蒙皮校验（skins/joints/JOINTS_0+WEIGHTS_0/skinned node），CLI 可单测/扫描 |
| `runs\...` | guide 自测、注入清单、日志（见第 6 节证据路径） |

## 2. Profile（`profiles\baosi_r14.json`）

解析顺序：`--profile <path>` → 环境变量 `MVPIPE_PROFILE` → `rd\mvpipe\profiles\` 下唯一 `*.json`；
有多个且未指定就报错并列出候选（方便 R11 加第二个角色，而不是悄悄用错人）。
`mvpipe.py` 内没有任何角色名/prompt 字面量，全部来自 profile。

关键字段：

```json
{
  "schema": "mvpipe-profile/1",
  "name": "baosi_r14",
  "frozen": {"git_tag": "r14-frozen", "commit": "855b390"},
  "sheet": "r11/shots/01_job-1795756465806436/ref.jpg",
  "costume_anchor": "r14/refs/costume_anchor_01.png",
  "prompt": "（逐字 = R14 r14_window_batch.py 的 PROMPT）",
  "prompt_neg": "（逐字 = R14 PROMPT_NEG）",
  "seed_policy": {"type": "idx_offset", "base": 700000000000000, "step": 1},
  "geometry": {"width": 1344, "height": 768, "frames": 124, "fps": 24,
               "cfg": 1.0, "steps": 6, "audio": "forced",
               "ref_order": ["sheet", "costume_anchor_if_exists", "guide", "window.wav"]},
  "source": "D:/AI-Design/mp4/oda/repro-spider-20261119/source.mp4",
  "guide": {
    "default_backend": "mannequin",
    "mannequin": {"script": "mocap/r14_mannequin_guide.py", "rig_blend": "mocap/r09/rigged_fast.blend",
                   "engine": "workbench", "engine_cpu": "cycles", "cpu_samples": 12, "crf": 16},
    "glb": {"validator": "mvpipe/glb_validate.py", "min_joints": 20, "samples": 12,
             "renderer": "mvpipe/glb_guide_render.py",
             "candidate_dirs": ["h3d/output", "mocap/hull3_baosi/output", "mocap/out_shot01"]}
  },
  "dance_blocks": [{"name": "A", "start": 45.0, "end": 62.0, "suggested_t0": 45.0}, ...]
}
```

### 2.1 字段与规则

| 字段 | 必需 | 规则 |
|---|---|---|
| `schema` | 是 | 固定 `"mvpipe-profile/1"`（不符 = FAIL） |
| `name` | 是 | 建议与文件名一致（不一致只 WARN，因为 `--profile <名字>` 靠文件名解析） |
| `sheet` | 是 | 三视图；相对 `rd/` 的 posix 路径或**绝对路径**（第二角色的图在 `D:/AI-Design/mp4/...` 下） |
| `costume_anchor` | 否 | 图片路径，或 `null` / 省略。**null 合法**：tela 只传 sheet+guide+window.wav，不会误传别的角色的 anchor；非 null 但文件缺失 = FAIL |
| `prompt` / `prompt_neg` | 是 | 锁定服装/角色的 prompt；neg 至少含 比基尼/泳装/裸露/两件式/短上衣/肚兜/脐/腰腹裸露 |
| `seed_policy` | 是 | `{type:"idx_offset", base, step}`，seed = base + idx*step；不同角色用不同 base 区间 |
| `geometry` | 是 | 窗口契约 `1344x768 / 124f / 24fps`；`cfg=1.0 / steps=6 / audio=forced` 与 R14 一致 |
| `source` | 是 | 原版舞蹈视频；相对 `rd/` 或绝对路径；**必须有音轨**（assemble 要原声） |
| `guide` | 是 | `default_backend` + mannequin（script/rig/engine）+ glb（validator/min_joints/renderer/candidate_dirs） |
| `dance_blocks` | 建议 | `{name,start,end,suggested_t0}` 列表；`profile --check` 会验证 `t0+124/24 <= source 时长` |

`costume_anchor: null` 的判据与输出（`mvpipe profile --check jiuwei_r15` 实测）：
`[PASS] costume_anchor null（允许：无 anchor 时 tela 只传 sheet）`。
R11 的 jiuwei 没有 anchor 图，这是预期状态；等有服装锚点后把路径填回去即可，其余命令不变。

注意：`run` 调用的 `r14_window_batch.py` 目前仍冻结硬编码 sheet/source/prompt/seed/几何；
`run --source/--sheet`（或 profile 值）与它不一致会**直接报错**，不会跑错片。要真正换角色/换片，
需要等 batch 接 profile（R06/R07 的 GLB 渲染器也是同一处 gate）。

## 3. 命令与实测

以下命令都在 `D:\AI-Design\tela-native\rd\mvpipe` 下执行，`$PY` 为产线 python
`D:\AI-Design\mocap\env\Scripts\python.exe`（任一 python 3.10+ 也能跑 mvpipe 本身）。

### 3.1 环境自检（含两种 backend）

```bat
%PY% mvpipe.py doctor
%PY% mvpipe.py doctor --json
```

实测：**19/19 PASS，exit 0**。新增 6 项：profile（baosi_r14，sheet/source/anchor 齐）、sheet、
costume anchor、source.mp4（1280×720 / 6386f / 212.950s / audio=True）、
guide backend: mannequin（blender 5.2.0 LTS + r14_mannequin_guide.py + rigged_fast.blend，124f@workbench）、
guide backend: glb（validator 可用；扫 58 个 GLB，已绑定 1 个 baosi_skinned.glb joints=22；renderer=mvpipe/glb_guide_render.py，实测品质不可用 → 见 3.4 / `R15_GLB.md`）。

### 3.2 mannequin：从 motion.json 现场生成 guide（fast，无 GPU 用 cycles）

```bat
%PY% mvpipe.py guide --motion r14/windows/wA/w301/motion.json ^
    --tag selftest_301 --engine cycles --out mvpipe/runs/guide/selftest_301
```

- 默认 backend = `mannequin`；`--motion` 相对路径按 **rd** 解析（不是 CWD）。
- 命令实际执行：`blender -b -P rd\mocap\r14_mannequin_guide.py -- --shot 301 --motion <abs> --res 1344x768 --out mvpipe/runs/guide/selftest_301 --tag selftest_301 --engine cycles`
- 产物：`runs\guide\selftest_301\guide_shot301_selftest_301.mp4` + 同目录 metrics json；
  manifest 写 `runs\selftest_301\guide_301_mannequin.json`（motion_sha256、guide_sha256、probe、command、wall_s）。

实测（`--engine cycles`，CPU，**未用 GPU**）：

| 项 | 实测 |
|---|---|
| guide | 1344×768，h264，124 帧，5.166667s，24.00fps，无音轨 |
| 文件 | 738,012 B，sha256 `b022e024874781e8743cbc39a0fe11a5dcc883941dd2765bdb722bf2f4373802` |
| 耗时 | wall **787.0s**（脚本内 `GUIDE_DONE s=780.4`，≈6.3s/帧） |
| metrics | `engine=cycles render_s=780.4 dzf=1.2749 cam_dist=4.44` |
| 对照 | R14 workbench（GPU）`render_s=15.7s/124 帧`；cycles CPU 慢约 50×，仅供无 GPU 验收/回归 |

> `--engine workbench` 会吃 GPU（默认值，产线正常路径）；本机验收时 GPU 正被 R15 渲染批次占用，
> 所以自测强制 `cycles`。两者输出几何/镜头完全一致，只差渲染器与耗时。

### 3.3 GLB：未绑定 → 明确失败（exit 2）

```bat
%PY% mvpipe.py guide --backend glb --glb h3d/output/baosi_hull3.glb --json
```

实测 exit 2、`error_code=glb_validation_failed`，4 条原因逐条打印：

```
skins=0：没有骨架绑定（GLB 是未蒙皮的静态网格/场景）
关节总数=0 < 20：骨架关节不足（人体至少 20）
没有任何 mesh primitive 同时含 JOINTS_0 与 WEIGHTS_0：缺少蒙皮权重（skin weights）
没有 node 引用 skin：缺少 skinned node / armature 结构
```

（`baosi_hull3.glb` 35,673,152 B；错误信息另附处理建议：改用 `--backend mannequin`。）

扫描全部 58 个候选 GLB 的结果：**已绑定(pass)=1**（`mocap\out_shot01\baosi_skinned.glb`，
skins=1/joints=22/skinned_meshes=1/animations=1/3,428,708 B），其余 57 个未绑定。
`walk_demo.glb` 有 23 joints 但 skinned_meshes=0（缺权重）同样被拒。

### 3.4 GLB：已绑定 → 真渲染（R15/R06 已接；品質實測見 `R15_GLB.md`）

```bat
%PY% mvpipe.py guide --profile baosi_r14 --backend glb ^
  --glb mocap/out_shot01/baosi_skinned.glb ^
  --motion r14/windows/wA/w301/motion.json --shot 301 ^
  --tag r07_glb --engine cycles --samples 12
```

流程：validator（4 條 gate）→ profile 的 `guide.glb.renderer`（= `mvpipe/glb_guide_render.py`）→
`blender -b -P`（純 Python 解析 GLB + 與 mannequin 完全相同的 FK 約定 + 4-influence LBS）→
probe 124f/1344×768/24fps → 寫 `runs\<tag>\guide_<idx>_glb.json`（joints/skins/weights_source/mode/wall_s/s_per_frame）。
`--mode baked` 播 GLB 自帶 animation；`--only 1,20,40` 只渲部分幀做 sanity。

**實測結論（誠實）**：`baosi_skinned.glb` 的 r09 fallback 權重（bone-heat FAILED）導致 **6/6 抽樣幀碎裂/尖刺**、
每幀 1.4–4.2% 有效邊拉伸 >2×（最大 13–42×）；**R07 不要用 GLB guide**，正式生產維持 mannequin。
渲染器保留為 R06 真 rig 到手後的驗證工具（同一 validator + 同一命令複驗）。完整數字見 `R15_GLB.md`。
`renderer` 若被設回 null/檔案不存在 → `error_code=glb_renderer_not_attached`、exit 2。

### 3.5 run：默认 mannequin（与 R07 byte-compatible）

```bat
%PY% mvpipe.py run --t0 89.0 --windows 3 --tag w04
```

不传 `--backend/--guide-dir` 时仍是**单次** `r14_window_batch.py` 调用（cut→mocap→json→guide→tela），
参数与 R07 完全一致。`run --backend mannequin --guide-dir <dir>` 则进两段式（同 3.6，只换 guide 来源）。

### 3.6 run：外部 guide 注入（two-phase，GLB 正式路径预留）

```bat
%PY% mvpipe.py run --backend glb --guide-dir D:\path\to\guides --t0 89.0 --windows 3 --tag w05
```

流程：`_select_guides` 预检（每窗 124f/1344×768/24fps，fps 容差 0.01）→
`batch --until-stage json` → `_inject_guides` 把 `<guide-dir>\guide_shot<idx:02d>_<tag>.mp4`
复制到 `rd\r14\windows\<tag>\wNNN\guide_shot<idx:02d>_<tag>.mp4` → `batch --from-stage tela`。

守衛（都已单测）：

- 目标已存在且 sha256 不同 → `RuntimeError：目标已存在不同内容的 guide，拒绝覆盖（r14 冻结产物）`，不写盘；
- 目标已存在且 sha256 相同 → `copied=False`（幂等，可安全重跑）；
- guide 帧数/尺寸/fps 不符 → 预检直接失败，batch 不启动；
- `--backend glb` 但没给 `--guide-dir` → 早失败（exit 2，state/run 目录都不建）。

注入清单：`runs\<tag>\guide_injection.json`（每窗 source/target/sha256/copied）；
run 结束写 `runs\<tag>\run_<stamp>.json`（backend/profile/guide_injection/times/start_idx/windows/wall_s）。

### 3.7 JSON 模式

`guide --json` / `run --json` 失败时**只输出一个 JSON**（`ok=false`、`error_code`、`error`），exit 2，
可直接给上游脚本解析；不会混入人类可读日志。

## 4. 退出码

| 码 | 含义 |
|---|---|
| 0 | 成功（含 qc SKIP、全部 PASS） |
| 2 | 失败：参数错 / profile 解析失败 / GLB 未绑定 / renderer 未接 / guide 预检不符 / 缺 clip / verify FAIL |

## 5. 已知限制

1. **GLB 渲染器已接但品質不可用**：`baosi_skinned.glb` 是 r09 fallback 權重，實測 6/6 抽樣幀碎裂；
   `--backend glb` 可渲染但 R07 不建議採用（詳見 `R15_GLB.md`）。未來真 rig 到手時重跑同一 validator + 渲染命令即可複驗。
2. **workbench 吃 GPU**：profile 默认 `engine=workbench`（产线正常路径）；无 GPU 环境用 `--engine cycles`（CPU，约 6.3s/帧）。
3. **batch 仍冻结**：`run` 阶段脚本硬编码 sheet/source/prompt/seed/几何；profile 与它不一致时 `run` 报错。
   R11 换角色/换片需要 batch 接 profile（本包未改 `rd\mocap\*.py`）。
4. **多 profile**：`profiles\` 现有 `baosi_r14` + `jiuwei_r15`，必须显式 `--profile`（否则报错列出候选）；
   `doctor` 默认把这种歧义当 R11 正常状态（14/14 PASS），`doctor --profile <name>` 才是 19 项细查。
5. **第二来源不是原始素材**：chang_e 是先前交付的成片（含硬切/字幕/调色），且镜头长 121 帧 < 124 帧窗口，
   窗口必带相邻镜头 3 帧；其 strict `full_body` 几乎全 0（及地长裙遮踝），见第 8 节。
5. **tela 阶段需 GPU + h3 serve**；GPU 锁由 gpu_sched 串行化，同一 tag 不要并行。
6. `guide --out` 必须在 `rd` 内（脚本要求相对 rd 的 posix 路径）。
7. 本机验收在 Lead 的 R15 渲染批次进行中完成，**全程未占用 GPU**（mannequin 自测用 cycles CPU；doctor 只读 health/锁状态）。

## 6. 证据路径（全部在 `rd\mvpipe\`）

| 证据 | 路径 |
|---|---|
| mannequin guide 自测 | `runs\guide\selftest_301\guide_shot301_selftest_301.mp4`（738,012 B / 124f / 1344×768 / 5.166667s） |
| 自测 manifest | `runs\selftest_301\guide_301_mannequin.json`（含 command / sha256 / probe / metrics / wall_s） |
| 自测日志 | `runs\selftest_301\guide_301_mannequin.log`（17838 B，逐帧 Saved） |
| metrics | `runs\guide\selftest_301\r14_guide_metrics_shot301_selftest_301.json` |
| doctor JSON | `runs\_doctor.json`（19/19 PASS） |
| GLB 单测 | `python glb_validate.py h3d/output/baosi_hull3.glb`（rc=2，4 条理由）、`python glb_validate.py mocap/out_shot01/baosi_skinned.glb`（rc=0） |
| GLB 扫描 | `python glb_validate.py --scan h3d/output mocap/hull3_baosi/output mocap/out_shot01`（58→59 个，1 个 pass） |
| GLB 渲染實測（R15/R06） | `runs\glb_selftest\montage_shot301_glb_retarget.png` / `..._baked.png` / `guide_shot301_glb_full124.mp4`；完整數字見 `R15_GLB.md` |
| 第二来源 1fps 墙 | `runs\survey_chang_e\grid.png`（10,544,400 B / 2240×2688） |
| 每镜头首帧墙 | `runs\survey_chang_e\shots.png`（2,840,947 B / 2144×770） |
| body_valid 全扫 | `runs\survey_chang_e\sweep_rates.txt`（40 行）与 `runs\survey_chang_e\sweep\shot_XXX\body_valid.json` |
| 候选 body_valid | `runs\survey_chang_e\cand_*\body_valid.json`（7 个候选） |
| profile 检查 JSON | `runs\survey_chang_e\profile_check_jiuwei.json`（ok=true，13 PASS / 1 WARN） |

## 7. 复现清单（copy-paste）

```bat
cd D:\AI-Design\tela-native\rd\mvpipe
set PY=D:\AI-Design\mocap\env\Scripts\python.exe

%PY% mvpipe.py doctor
%PY% mvpipe.py profile --check jiuwei_r15
%PY% mvpipe.py doctor --profile jiuwei_r15
%PY% mvpipe.py guide --motion r14/windows/wA/w301/motion.json --tag selftest_301 --engine cycles --out mvpipe/runs/guide/selftest_301
%PY% mvpipe.py guide --backend glb --glb h3d/output/baosi_hull3.glb --json
%PY% mvpipe.py guide --backend glb --glb mocap/out_shot01/baosi_skinned.glb --json
%PY% mvpipe.py run --t0 89.0 --windows 3 --tag w04
```

> 注：`run --t0 89.0` 会跑 tela（需要 GPU + h3 serve）；GPU 被占用时先等锁或用 `--no-lock`（外部已持锁）。

## 8. R15/R11 — 第二角色与第二来源（`jiuwei_r15`）

### 8.1 边界（先说明白）

- 盘上只有一支真正的原始舞蹈 source（`repro-spider-20261119\source.mp4`）。第二支来源用**先前交付的独立舞蹈 MV**：
  `D:\AI-Design\mp4\oda\chang-e-20261118\delivery\chang_e_master_768p.mp4`（嫦娥 master，有自己的音乐/编舞）。
  它是已渲染成片，不是未渲染素材；这点在报告里必须原样说明。
- 第二角色三视图：`D:\AI-Design\mp4\oda\characters\jiuwei_meiyan_v2.jpg`（1280×720，九尾妖姬·魅焰版，紫金）。
  原设定服装是宝石比基尼 → profile 用 prompt 锁成【紫金及地长裙】，`costume_anchor = null`（无锚点图）。
- 本机全程 **CPU only**：没有启动 GVHMR、tela、Blender（workbench 会占 GPU）。下面“未验证”的部分都已列出。

### 8.2 第二来源实测（ffprobe）

| 项 | 实测值 |
|---|---|
| 文件 | `chang_e_master_768p.mp4`，116,537,322 B |
| 视频 | h264，**1344×768**，24/1 fps，**4826 帧**，201.083333s |
| 音频 | aac，**96000 Hz 2ch**，201.080000s |
| 镜头网格 | 40 个镜头：前 39 个各 **121 帧 = 5.041667s**，最后 1 个 107 帧；硬切在 t = k×5.041667s |
| 与 124 帧窗口的关系 | 124 帧窗口比单个镜头长 3 帧（0.125s）：任何窗口都会带相邻镜头 3 帧，不可能“完全不出镜头” |

> 注意：任务里写的“720p / 46.67MB”与实测不符：实际 1344×768（文件名也是 768p）、116.5MB。以 ffprobe 为准。

1fps 缩略图墙：`runs\survey_chang_e\grid.png`（202 格，2240×2688，10,544,400 B）；
每镜头首帧墙：`runs\survey_chang_e\shots.png`（40 格，2144×770，2,840,947 B）。

### 8.3 `r15_body_valid.py` 实测（3–5 个 124 帧候选 + 40 镜头全扫）

7 个候选（都从硬切点 t=k×5.041667 起，124 帧）：

| t0 (s) | 对应画面 | present | strict full_body | span_mean |
|---|---|---|---|---|
| 40.333333 | 0:40 月前背影全身 | 0.968 | 0.000 | 0.463 |
| 55.458333 | 0:55 全身正面舞姿（长袖飘带） | 0.976 | 0.000 | 0.799 |
| 75.625000 | 1:15 双人月前（画面明显有人） | **0.000** | 0.000 | 0.000 |
| 110.916667 | 1:50 全身舞动、广袖翻飞（视觉最佳） | 1.000 | 0.000 | 0.451 |
| 166.375000 | 2:46 月前背影飘带 | 0.960 | 0.040 | 0.401 |
| 171.416667 | 2:51 月+女子全身 | 1.000 | 0.000 | 0.710 |
| 191.583333 | 3:11 宫殿全身 | 0.347 | 0.000 | 0.107 |

40 镜头全扫（`runs\survey_chang_e\sweep_rates.txt`）：strict `full_body` 最高只有
**0.226**（t=65.541667，背面屋顶）、0.169（t=25.208333，纱帐剪影，疑误检）、0.113（t=151.25），
大多数镜头为 0；14 个镜头 present=0（月亮/空镜）。

结论：**strict full_body 在这支 MV 上不可用**——及地长裙遮住脚踝，MediaPipe 永远不给 ankle visibility≥0.5。
`t=75.625` 画面明明有两个人却 present=0.000（同一 clip 重跑仍 0），是 MediaPipe 对这类风格化远景的漏检。
所以选窗用 `present≥0.9 + span_mean + 视觉舞蹈动作`，并把 full_body=0 作为“GVHMR 脚部不可信”的上游警告。

### 8.4 推荐窗口（用于 `run --t0`）

| 优先级 | t0 (s) | 帧号 | 理由 |
|---|---|---|---|
| **B（主推）** | **110.916667** | 2662 | 1:50.917 全身舞动、广袖翻飞；present=1.000, span=0.451；视觉最佳舞蹈镜 |
| A（次选） | 55.458333 | 1331 | 0:55.458 全身正面站姿/飘带；present=0.976, span=0.799 |
| C（备选） | 40.333333 | 968 | 0:40.333 月前背影全身、云海长裙；present=0.968, span=0.463 |

这三个 t 都已写进 `profiles\jiuwei_r15.json` 的 `dance_blocks`（`profile --check` 验证覆盖到 201.083333s 内）。
窗口末尾会带下一镜头 3 帧（0.125s）；若要“零越镜”，只能把窗口改成 121 帧（违反 124 帧契约）或接受这 3 帧。

### 8.5 `mvpipe profile --check`（新增子命令）

```bat
%PY% mvpipe.py profile --check jiuwei_r15
%PY% mvpipe.py profile --check baosi_r14
%PY% mvpipe.py profile --check jiuwei_r15 --json
%PY% mvpipe.py profile                      &rem 列出 profiles/ 下全部
```

实测 `--check jiuwei_r15`：**13 PASS / 1 WARN / 0 FAIL，exit 0**（JSON 存 `runs\survey_chang_e\profile_check_jiuwei.json`）：

```
[PASS] schema / name / sheet / costume_anchor(null) / prompt(263 字符) / prompt_neg(77 字符，缺失:无)
[PASS] geometry 1344x768/124f/24fps/cfg=1/steps=6/audio=forced
[PASS] sampling (cfg/steps) / seed_policy(710000000000000+idx)
[PASS] source chang_e_master_768p.mp4 -> 1344x768, 4826 帧, 201.083s, 24.00fps, audio=True
[PASS] dance_blocks 覆盖 chang_e_A/B/C
[PASS] guide.mannequin / guide.glb(renderer=None→gate)
[WARN] run 兼容 (batch) 与冻结 batch 不同: source, sheet
```

回归：`--check baosi_r14` = **14 PASS / 0 WARN / 0 FAIL**。
`doctor` 默认（profiles/ 有 2 个）现在 14/14 PASS，profile 那行会写明“多角色为 R11 正常状态，需 --profile”；
`doctor --profile jiuwei_r15` = **19/19 PASS**（anchor=null 行 PASS）。

### 8.6 第二角色的完整命令（需要 GPU 的步骤已标注）

```bat
cd D:\AI-Design\tela-native\rd\mvpipe
set PY=D:\AI-Design\mocap\env\Scripts\python.exe

%PY% mvpipe.py profile --check jiuwei_r15
%PY% mvpipe.py doctor --profile jiuwei_r15

rem ① mocap：对 chang_e 的 124 帧窗口跑 GVHMR（需要 GPU；本机未跑）
rem    run 阶段目前仍被冻结 batch 的硬编码 SRC/SHEET/ANCHOR/PROMPT 挡住（WARN 已说明）

rem ② mannequin guide（CPU 可跑；与 baosi 相同 22 关节 FK）
%PY% mvpipe.py guide --profile jiuwei_r15 --motion <motion.json> --engine cycles --tag jiuwei_301

rem ③ tela：用 jiuwei sheet + guide + 原声窗口（需要 h3 serve + GPU；本机未跑）
rem ④ assemble/qc：CPU 可跑，但要等 ①③ 的 clip
```

### 8.7 哪些“需要 GPU / 未验证”（诚实清单）

| 环节 | 状态 |
|---|---|
| profile schema / 路径 / prompt / seed / source 时长 / dance_blocks 覆盖 | **已验证**（CPU，本机） |
| 第二来源 ffprobe 几何/帧数/时长/音轨 | **已验证**（CPU，本机） |
| 3–5 候选 + 40 镜头 body_valid 率 | **已验证**（CPU，MediaPipe） |
| mannequin guide（cycles CPU） | 已在 baosi 的 motion.json 上验证过同一脚本；jiuwei 的 motion.json 还不存在（要先跑 GVHMR） |
| GVHMR mocap（chang_e 窗口 → motion.json） | **需要 GPU，本机未跑** |
| tela 渲染（jiuwei sheet + anchor=null） | **需要 GPU + h3 serve，本机未跑** |
| `run` 端到端（batch 用 jiuwei profile） | **未验证**：batch 仍硬编码 R14 的 SRC/SHEET/ANCHOR/PROMPT，需 Lead 在 `rd\mocap\*.py` 接 profile（本包不改 mocap） |
| assemble / verify / 音画同步 | CPU 可跑，但需要①②③的真实 clip，故**未验证** |
| `doctor --profile jiuwei_r15` | **已验证 19/19 PASS**（只读 health/锁/文件，不占 GPU） |
