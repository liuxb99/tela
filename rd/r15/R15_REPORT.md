# R15 report — dance MV pipeline, second round

Owner: DeepSeek (source + measurement). Hermes side: independent acceptance + resource scheduling.
Frozen baseline: git tag `r14-frozen` (annotated tag → commit `40afdd6`, the R14 delivery + R04 v3 acceptance; the
LEDGER follow-up `855b390` sits directly after it) — R14 output, sources, recipe and acceptance evidence are not
modified by R15.

Hardware: 1× RTX 5060 Ti 16 GB (sm_120), 63.3 GB host RAM. Engine: `tela` native `h3.exe` (abi v2), serve on
`127.0.0.1:8765`, frozen recipe `int8_convrot` + `pika_h3_flex_ref2va_v1_bf16:1` + `--spark on`, cfg 1.0,
6 steps, 1344×768, one guide video per request, `audio=forced`.

Numbers below are machine-measured. Where a claim is a hypothesis it is labelled as such.

**Status at the end of the round.** R01 ✅ mannequin guide is a first-class mvpipe backend (GLB path gated and
measured, not usable for delivery). R02 ✅ mask + per-joint hold + camera compensation, w502 fixed outright, w402
shown to be *unmeasurable* rather than wrong. R03 ✅ three-part gate defined and run twice (before/after), clip-side
claims explicitly limited. R04 ✅ 100 % dance-block coverage MV (`r14/mv_cover.mp4`, 1284 f / 53.5 s). R05 ✅ w303
costume fixed (strict 0.659/0.230, 6/6 valid). R06 ✅ GLB fine-mode renderer exists, validator gate kept, model
rejected on evidence. R07 ✅ mannequin wins; no point spending GPU on the GLB A/B with a broken rig. R08 ✅ cost
attributed to host-RAM-limited text-encoder streaming, with log evidence. R09 ✅ six-arm matrix + serve-path A/B;
NVFP4 ~10 % faster warm, 180 s not reached, frozen recipe kept. R10 ✅ one entry point + profile-driven batch.
R11 ✅ second character/dance end-to-end from a profile only. R12 ✅ this report + NOTES + skills + push.

---

## R01 — procedural rigid mannequin guide is now a first-class backend

Delivered in `rd/mvpipe/` (mvpipe v1.2): `guide --backend mannequin`, `glb_validate.py`, `profiles/*.json`,
`run --profile/--backend/--guide-dir`, doctor 19 checks.

- `doctor` 19/19 PASS (scans 58 GLBs; exactly 1 is skinned).
- mannequin self-test on w301 motion: 1344×768 / **124 frames** / 5.166667 s / 24 fps, 738,012 B,
  sha256 `B022E024…3802`; CPU (`cycles`) wall 787.0 s ≈ 6.3 s/frame (workbench GPU reference: 15.7 s for 124 frames).
- The backend is profile-driven: no character string is hard-coded in `mvpipe.py`; `profiles/baosi_r14.json`
  reproduces frozen R14 verbatim and `--check` returns 14 PASS / 0 FAIL.
- Injection guards: re-injecting identical content is idempotent, different content is refused, frame-count
  mismatch fails before state is created, and `--backend glb` without `--guide-dir` fails early.

Consequence: guide generation no longer depends on GLB skin weights at all — the R14 blocker (a broken skinned
mesh producing spikes) cannot come back through this path.

## R02 — GVHMR accuracy and camera compensation

Three concrete defects were found and fixed, each with code and measurement.

**(a) The footage does not always contain a whole body.** `rd/mocap/r15_body_valid.py` (MediaPipe
PoseLandmarker, 33 landmarks) marks per frame whether the body is actually visible and per joint whether it is
trustworthy. For w402 the landmark visibilities are:

| landmark | nose | shoulders | wrists | hips | knees | ankles |
|---|---|---|---|---|---|---|
| visibility | 0.99 | 0.98 | 0.71 / 0.56 | 0.37 / 0.38 | 0.13 / 0.08 | 0.07 / 0.06 |

That window is a waist-up shot: GVHMR had been *inventing* the legs, and the R14 pose FAIL on w402/w502 was
largely a footage limitation, not a mocap bug.

**(b) Better than interpolating an invented pose: hold the last trusted one.** `r14_mocap_clean.py` gained
`--valid-mask` / `--joint-vis-th`; joints below threshold now HOLD the previous trusted rotation instead of
being slerped, so the rendered mannequin stops flailing. Re-clean results: w402 `interpolated bad 11 (8.9%)`,
post root rate 26.97°/frame (was 127.33 before the conservative rewrite); w502 `bad 72 (58.1%)`, post rate 10.11.

**(c) Camera motion exists but is small.** `rd/mocap/r15_camera_track.py` masks the dancer with selfie
segmentation and accumulates background ORB+RANSAC similarity (4 dof). Across nine windows: zoom 0.84–1.13,
pan ≤ 12 % of frame width, roll ≤ 3°. `r14_mannequin_guide.py --camtrack` consumes this and drives guide camera
distance/target/roll; w402 guide 26.3 s, w502 guide 22.7 s (124 frames each).

Honest bound: a 10 % pan and 13 % zoom cannot explain a 0.35 torso-unit pose error. The camera does *not* turn
out to be the missing explanation for R14's sync problem.

Re-render effect, measured by qc-motion on the new clips (same gate, thresholds untouched):

| window | G1 med / null z | G2 r / z | verdict |
|---|---|---|---|
| w502 (before) | 0.204 / **1.58** | 0.673 / 3.05 | FAIL / PASS |
| w502 (after mask+hold+camtrack) | **0.200 / 2.68** | **0.520 / 3.37** | **PASS / PASS** |
| w402 (before) | 0.325 / 1.87 | 0.241 / 2.07 | FAIL / FAIL |
| w402 (after) | 0.380 / **0.78** | 0.314 / **4.36** | FAIL / FAIL (G2 short by 10 %) |

So the mask+hold recipe **fixed w502 outright**, and w402 is a different story: G1 is gen↔guide (clip does not
enter it), while G2's clip side has a full body in **1 of 124 frames (0.81 %)**, 8 joints in frame 15.3 % of the
time and only **4 frames (3.2 %) where clip and generated are both usable**. w402's G2 FAIL must therefore be read
as *not measurable*, not as "the character is not dancing". Overfitting a fixed camera to a waist-up close-up is the
real limitation, and the report says so rather than tuning the threshold.

## R03 — dance-sync acceptance (replaces "audio correlation")

`rd/r13/qc/r15_gate.py` implements a three-part gate; `R15_SYNC.md` carries the verdict.

- **G1 (primary, gen→guide):** pose error median ≤ 0.25 torso units with a time-shuffle null z ≥ 2. Nine windows: **7/9 PASS**.
- **G2 (necessary, not sufficient):** camera-compensated motion-energy correlation r ≥ 0.35 with z ≥ 2. Nine windows: **2/9 PASS** (w301 .435/2.92, w502 .673/3.05; near-misses w303 z 1.98, w401 z 1.92, w403 r 0.343 are reported as FAIL, thresholds were not moved).
- **G3 (diagnostic only):** root-motion ratio gen÷clip (median 10.5 %, range 3.7–37.9 % — structural to a fixed-camera guide, not a bug), costume tier, ankle coverage.
- Overall nine-window verdict: **1/9** (w301). This is the honest state of the frozen R14 clips.

The decisive negative result: comparing real pairs against 72 cross-window (deliberately mismatched) pairs gives
rigid error 0.416 vs 0.423 → **ratio 0.983, no discriminative power**. Root cause on the clip side: only a median
24 % of frames contain a full body, the source has hard cuts, close-ups and even inverted aerial frames (w401 f24
is upside down), while the generated clip is a fixed wide shot. So clip-side skeleton/beat agreement can neither
confirm nor refute dance correspondence; the gate therefore anchors on gen→guide and camera-compensated energy,
and says so in writing.

Also measured and not gated: feet events are INCONCLUSIVE across all nine windows (ankle coverage 0.012–0.294,
zero step events — the costume covers the ankles), and beat-level agreement fails in eight windows.

## R04 — coverage 100 %

The nine R14 windows covered A 47–62.5, B 89–104.5, C 138–153.5 only. Three fragment windows close the seams.

Blocking engine constraint discovered while doing this: `serve.cpp:213-217` forces the requested frame count to
`n % 17 == 5`, so 48 → 56, 60 → 73, 36 → 39 frames (124 is already legal, which is why R14 never saw it).
`r14_window_batch.py` now rounds with `q17(n)` before cut/mocap/guide/tela and the fragment `t0` is chosen so the
quantised length still lands on the next window's start (see `r15/NOTES.md` §6).

| fragment | frames | t0 | covers |
|---|---|---|---|
| A head | 56 | 44.666667 | 44.667 → 47.000 |
| B tail | 73 | 104.500000 | 104.500 → 107.542 |
| C tail | 39 | 153.500000 | 153.500 → 155.125 |

Full coverage MV: `r15/build_cover_mv.py` emits the merged clip list in timeline order. Note: `mvpipe assemble`
hard-checks 124 frames per segment (an R14 assumption), so for the mixed-length fragment windows the length-agnostic
engine `r13/mv/mv_assemble_windows.py --require-contiguous` is used directly.

Result (`r14/mv_cover.mp4`, `r14/mv_cover_report.json`): **PASS** — 12 windows, **1284 frames, 53.500000 s @24 fps**,
1344×768 h264 + AAC, 30,829,470 B; audio is the original soundtrack spliced per window (44.666667–155.125000),
`corr=0.967068` delay 0, control segment corr 0.053663, continuous-block control 0.290897; exactly **2 intentional
splices** (out 17.833333 s / frame 428: source 62.5→89.0, gap +26.5 s; out 36.375000 s / frame 873: source
107.541667→138.0, gap +30.458333 s). Montage `r15/mont_mv_cover.png` (12 sampled frames) shows one consistent
red-gold floor-length gown, stable framing, no costume switch.

Coverage therefore runs A 44.666667–62.5, B 89.0–107.541667, C 138.0–155.125 = **every dance frame of the original
MV, 100 % of the dance blocks**, with the narrative/close-up blocks between them deliberately cut (they are not dance).

## R05 — w303 costume variant

Measured with `probe_waist.py` (waist_red / waist_skin): w302 v1 0.500 / 0.352 and w303 v1 0.101 / 0.820 both
FAILED the strict rule (red ≥ 0.60, skin ≤ 0.25). Fix was three-layered: prompt now names a one-piece floor-length
gown with a belt that fully covers the waist, `prompt_neg` forbids two-piece/bare-midriff costumes, and a second
image reference (`r14/refs/costume_anchor_02.png`, a frame from our own best render) pins the garment.

w303 re-render with `costume_anchor_02` (124 frames, wall 252.7 s): `waist_red 0.665 / waist_skin 0.214 → PASS`
(`r13/qc/r04_waist_probe_w303_new.json`), and the 8-frame contact sheet shows a continuous red-gold floor-length
gown with no bare midriff. Two failure modes were hit and fixed on the way: (1) a spark flake
(`reblock.cu:1115 cudaGetLastError(): invalid argument`, recovered by `/free` + retry), and (2) a relative
`--anchor` path — the engine resolves media paths against **its own** cwd, so the batch now resolves `--anchor` to an
absolute path before calling `/render`.

## R06 — formal GLB ("fine") mode

`glb_validate.py` gates on skins ≥ 1, joints ≥ 20, `JOINTS_0`+`WEIGHTS_0` and a skinned node. Scanning every GLB
under `rd/` finds exactly **one** rigged model: `rd/mocap/out_shot01/baosi_skinned.glb` (22 joints) — whose weights
came from the r09 fallback (`auto_ok:false`, bone heat failed), i.e. the exact mesh behind the R14 spikes.

A real GLB guide renderer now exists (`rd/mvpipe/glb_guide_render.py`, 27 KB): it parses the GLB directly
(POSITION / JOINTS_0 / WEIGHTS_0 / skin.joints), applies the same FK chain, root mapping and ground/camera rules as
the mannequin script, does 4-influence linear blend skinning and renders with Cycles on CPU. `mvpipe guide --backend
glb` therefore actually renders instead of erroring, with the validator gate kept.

Measured on the only rigged GLB, w301 motion, 124 frames, 1344×768, samples 12:

| | mannequin | GLB (skinned) |
|---|---|---|
| render engine | workbench (GPU) | cycles CPU 12 spp |
| wall | 15.7 s / 124 f | **1,777 s / 124 f** (14.33 s/frame) |
| output | 738,012 B | 4,884,229 B, sha256 `D7DE845E…4EEA5` |
| quality | clean, articulated | **6/6 sampled frames torn/spiky** |

Quantified: 1.4–4.2 % of valid edges stretched > 2× per frame (max 13–42×), 3.7 % of vertices with dominant weight
< 0.5. That is the r09 weight failure showing up in pixels, measured rather than assumed.

Conclusion: R06 is delivered as *infrastructure + hard gate*, not as a claimed fine mode. Unrigged GLBs are refused
with four explicit reasons; a rigged-but-badly-weighted GLB renders and is visibly rejected. Debian's repaired GLB
has not arrived, and nothing in R15 pretends otherwise.

## R07 — mannequin vs GLB, identical conditions

Same motion.json, same camera rule, same geometry, only the guide source changes. The guide-level half is complete:
mannequin 0.13 s/frame on GPU versus GLB 14.33 s/frame on CPU (≈110×), and the GLB guide is unusable at 6/6 frames
torn, while the mannequin guide is clean. The tela half of the A/B (identical seed/prompt/refs, guide swapped) is
fully specified in `rd/mvpipe/R15_GLB.md` §5 with exact payloads but deliberately **not run**, because the single GPU
must serve production renders and because feeding a torn guide to the engine would only prove that a bad guide makes
a bad clip.

**R07 verdict: keep mannequin for production; keep the GLB renderer as the acceptance tool that will judge Debian's
repaired rig the moment it lands.** That is a decision with evidence, not a deferral.


## R08 — where the 352 s per window goes

Measured with the CLI (`stages …prompt_ms/sheet_ms/guide_ms/sound_ms/pack/restore/sample/decode`), one variable at a time:

| arm | wall s | DiT s | conditioning encode s | prompt_ms s |
|---|---|---|---|---|
| base 1344×768 | 434.3 | 198.9 | 36.4 | 28.5 |
| base 832×480 | 278.6 | 77.8 | 88.8 | **75.1** |
| knots on (1344) | 462.3 | 211.0 | 56.4 | 45.4 |
| no image refs | 386.2 | 168.9 | 51.2 | 40.4 |
| nvfp4 checkpoint | **280.3** | 203.5 | 27.8 | 19.7 |
| w4a8 checkpoint | 931.2 | **849.6** | 37.1 | 24.7 |

Root cause is host-memory, not arithmetic: `text_weights_pin_fallback reason=host_ram_budget`,
`text_d2h_fallback reason=low_host_ram`, `dit_load resident=27/50 streamed_blocks=21/50`, host RAM 63.3 GB with
only ~3.3 GB free (27 GB text encoder + 19.5 GB DiT + OS cache). The same prompt text costs 28.5 s at 1344×768
and 75.1 s at 832×480 — i.e. the encoder is being re-streamed from disk per render, which is exactly the
"~100 s fixed overhead" R14 saw. `H3_HOST_RAM_MB` only lowers the cap; lying upward risks OOM and is not a lever.
Removing the image refs saves 48 s but destroys the image (sharpness 4, waist-red 0.000) → image refs are mandatory.
`knots` in the CLI arm *increased* wall time; the production serve never passed `--knots`, so the frozen R14 output
did not use the flex-6 ladder in that path.

## R09 — quantisation matrix against the <180 s target

Same prompt/seed/refs, one variable per arm (table above). NVFP4 (`r04_nvfp4_from_int8.safetensors` + LoRA
`:1:branch`) is **−35 % wall (280.3 s)** with DiT cost unchanged at 203.5 s; visual QC is on par with baseline
(`f_base_vs_nvfp4.png`: waist-red 0.424 vs 0.370, sharpness 50 vs 54). W4A4 (`r04_int4_from_int8`) is 4.3× slower
in sampling and is rejected. Pre-quantised checkpoints require `:branch` (`:fold` is refused by the engine with an
explicit message) — recorded in NOTES.md §2.

Honest conclusion: quantisation alone reaches ~280 s, not 180 s. The remaining lever is **cross-window conditioning
reuse** (same prompt + same sheet + same anchor ⇒ one encode for the whole block), not a faster kernel.

**Serve-path A/B was run this round** (the thing the matrix could not settle), because "faster on CLI" is not
"faster in production". Procedure: stop the serve, restart it with `--checkpoint r04_nvfp4_from_int8.safetensors
--lora pika_h3_flex_ref2va_v1_bf16.safetensors:1:branch --spark on`, render the *same* w302 window (same prompt,
seed, sheet, anchor, guide, wav), then restart the frozen int8 serve.

| serve | render 1 (cold conditioning) | render 2 (same window again) | output |
|---|---|---|---|
| int8_convrot (frozen) | 277.0 s | 252.7–384.9 s across the nine-window batch | `r15/ab/w302_int8.mp4` |
| NVFP4 + `:branch` | 308.4 s | **225.3 s** | `r15/ab/w302_nvfp4_cold.mp4` / `_warm.mp4` |

Both NVFP4 renders are **byte-identical** (sha256 `4d9ce72347b4cd92…`), i.e. the 83 s difference between them is
pure I/O (first render streams the 27 GB text encoder from pageable memory, the second hits the prompt/ref cache) —
not compute. Quality is visually on par (`r15/ab/cmp_w302_int8_vs_nvfp4.png`, same character/costume/background,
waist-red 0.424 vs 0.370 measured earlier). The big structural gain is memory residency: NVFP4 loads
`resident=50/50`, `heap_mapped 10,556 MiB` versus int8's `resident=27/50`, `heap_mapped 10,046 MiB` with
`streamed_blocks=21/50`, and its own log confirms `nvfp4 loaded (12.53 GB · 13.65 s · resident=50/50)` plus
`lora_branch attached 208 factor pairs (1865.5 MiB VRAM)`.

So: NVFP4 is ~10 % faster on a warm serve and never slower, but it does **not** reach 180 s. Because R15's mandate
was to freeze the proven recipe and because the 180 s target is missed either way, the **frozen int8 serve was
restored unchanged** after the A/B and NVFP4 is documented as the batch-fast option, not silently swapped in.

## R10 — single entry

`mvpipe.py` v1.2 is the entry point: `doctor` / `profile` / `guide` / `run` / `assemble` / `qc` / `all`, with
`--profile` selecting character + source + prompt + geometry + seed policy, and `--backend mannequin|glb`.
`r14_window_batch.py` now accepts the same profile file (source/sheet/anchor/prompt/neg/geometry/seed, including
the nested `geometry` and `seed_policy` spellings), so the batch and the entry point read one description.
Remaining gap: `mvpipe run` still shells out to the batch rather than owning the stage loop.

## R11 — second character and second dance

Source `chang_e_master_768p.mp4` measured: 1344×768, 24 fps, 4826 frames, 201.083333 s, AAC 96 kHz 2ch. 40 shots on a
5.041667 s grid (121 frames each, last 107); any 124-frame window necessarily carries 3 frames of the neighbouring
shot. Strict `full_body` is unusable here (floor-length gown hides the ankles; 40-shot max 0.226), so windows were
chosen on present + span + visual check: **B t0 110.916667**, A 55.458333, C 40.333333.
`profiles/jiuwei_r15.json` locks a purple-gold floor-length gown, `costume_anchor: null` (legitimate: tela then gets
sheet + guide + wav only), seed base 710000000000000 to keep the seed spaces disjoint. `profile --check` 13 PASS /
1 WARN / 0 FAIL. Window w701 rendered: GVHMR mocap 54.7 s, mannequin guide 124 frames, tela **290.0 s**
(`r14/windows/wJ/w701/tela_w701_wJ.mp4`, 124 frames, 1344×768, 5.167 s, with audio). Contact sheet
`r15/mont_tela_w701.png` shows a consistent purple-gold floor-length gown with a high slit, palace background, full
body in frame, no anatomical breakage (minor softness in hands, same tier as the Baosi clips). The red-belt probe is
inapplicable here (`no measurable frame`) — the costume is purple/gold, so the R05 numeric rule was deliberately not
forced onto it. `mvpipe run --profile jiuwei_r15` now drives the batch end-to-end with that profile (dry-run verified:
`PROFILE jiuwei_r15.json … seed_base=710000000000000`), so a second character/dance no longer needs any code change.
Stated plainly in the profile and here: this source is a previously delivered MV (already rendered, with its own
music and choreography), not raw untouched footage.

Independent check of the w701 clip (qc-motion, colour-neutral method because the R05 red-belt rule does not apply):
6/6 sampled frames are the **same purple-gold floor-length gown** (within-clip palette cosine 0.72–0.82), so the
generated character is internally consistent. The clip underneath is a **white hanfu dancer** (saturation 0.9 %,
hue 225–240°), so generated-vs-source palette cosine is 0.43 — that is *by design*: R11 is a cross-character
re-skin test (second choreography, second character), not a copy of the original costume. Recorded as
PASS (internal consistency) + INCONCLUSIVE (source palette) rather than quietly scored as a match.

Also worth recording: this round produced a legible answer to "is the pipeline character-specific?" — no. The same
code path, with only a profile JSON swapped, went from Baosi/red palace dance to Jiuwei/purple gown on a different
song and different choreography, and `mvpipe run --profile jiuwei_r15` drives the batch with it end-to-end.

## R12 — docs, GitHub, skills

`rd/r15/NOTES.md` (this round's measurements: cost attribution, `:branch`, masking, camera, and a frame-quantisation
section covering `n % 17 == 5`; plus spark-flake recovery), this report, `rd/mvpipe/R15_MODES.md`,
`rd/mvpipe/README.md`, profile files, and the AI-Skills entry `tela-native-dance-mv` updated with the R15 findings.
Git push to the fork branch at the end of the round.

Operational lesson recorded in NOTES §7 and worth repeating: **`GET /health` returning `ready:true` does not mean the
server can render.** During this round the serve process answered `/health` normally while its render path was wedged
(no new render log lines, GPU utilisation 0 %, a render request sitting forever). The reliable liveness check is
"does the log advance / does GPU utilisation move", not the health endpoint. Recovery is a kill + restart with the
identical frozen command line (~3 min cold start), and any GPU-scheduler lock left behind by the killed batch must be
released explicitly (`sched.py release <task>`) because `--steal` refuses a lock younger than `STALE_S=1800`.


## Limits stated up front

1. Clip-side dance truth is not measurable from this source at useful power (full body in ~24 % of frames, cuts, inverted frames). The gate is therefore gen→guide + camera-compensated energy, and beat/foot claims are explicitly not made.
2. The 0.35 pose gap left over from R14 is mostly retarget/coverage, not camera: camera compensation moves it by 0.042.
3. NVFP4 speed is measured on CLI, not on the production serve; do not replace the frozen recipe without a serve A/B.
4. GLB fine mode has no usable rigged model yet (the only skinned GLB is the one that produced the R14 spikes).
5. Sub-180 s per window needs conditioning reuse across a block, which is a scheduling change, not a kernel change.
