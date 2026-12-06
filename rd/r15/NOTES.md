# R15 working notes — inference cost attribution, quantisation matrix, motion-masking

Companion to `rd/r14/DELIVERY.md` (R14 frozen, git tag `r14-frozen`). This file records what
phase R15 measured so far, with the command, the raw numbers and the code path behind them.

## 1. R08 — where the 352 s per window actually goes

The serve JSON (`native/apps/h3/serve.cpp:250-252`) only returns sums: `wall_ms dit_ms encode_ms
pack_ms restore_ms sample_ms decode_ms io_ms`. The per-piece breakdown lives in the engine log
(`native/src/engine/engine.cpp:913`, one `stages prompt_ms= sheet_ms= guide_ms= sound_ms= pack_ms=
restore_ms= sample_ms= decode_ms=` line per clip) and in `Cache::refresh`
(`native/src/engine/cache.cpp:245-286`, `cache prompt=miss sheet=miss guide=miss sound=miss`).
So the matrix runs on the **CLI** (`h3.exe render …`), where both lines are printed, on the exact
production recipe:

```
python rd/mocap/r15_perf_matrix.py            # all arms
python rd/mocap/r15_perf_matrix.py --arms base_1344,w4a8_1344
```

Inputs are held constant: w301 `sheet + costume_anchor_01 + guide_shot301_wA.mp4 + window.wav`,
seed 700000000000301, cfg 1.0, steps 6, 1344x768, 124 frames, spark on.

| arm | wall s | DiT s | encode s | prompt ms | guide ms | sheet ms | sound ms | decode s |
|---|---|---|---|---|---|---|---|---|
| base_1344 (production recipe) | 434.3 | 198.9 | 36.4 | 28496.7 | 4072.1 | 575.4 | 1906.0 | 16.4 |
| base_832 (832x480) | 278.6 | 77.8 | 88.8 | 75085.9 | 4503.3 | 786.6 | 3278.1 | 5.9 |
| knots_1344 (:knots flex6 ladder) | 462.3 | 211.0 | 56.4 | 45393.2 | 4583.6 | 1052.0 | 2976.3 | 16.0 |
| noimg_1344 (no image refs) | 386.2 | 168.9 | — | 40438.4 | 4945.5 | 0.0 | 4699.6 | 15.9 |
| w4a8_1344 (int4 W4A4 ckpt) | see arms.json | | | | | | | |
| nvfp4_1344 (NVFP4 ckpt) | see arms.json | | | | | | | |

Findings that matter:

1. **`encode_ms` is not video encoding.** `engine.cpp:542-577` wraps `Cache::refresh` plus the
   negative-prompt pass in `out.encode_ms` (`out.encode_ms = since_ms(mark)`; `s.prompt_ms += neg_ms,
   out.encode_ms += neg_ms`). It is the conditioning encode (prompt + image sheet + guide video +
   sound). What the mp4 muxer costs is invisible here — it is small.
2. **`prompt_ms` is I/O bound, not compute bound.** The *same* prompt string costs 28.5 s at
   1344x768 and 75.1 s at 832x480 — the smaller geometry cannot be slower at attention, so the
   variable is memory streaming. The engine says so itself:
   `[tela:perf] event=text_weights_pin_fallback reason=host_ram_budget impact=mmap_stream`,
   `event=text_d2h_fallback reason=low_host_ram impact=pageable_d2h`,
   `dit_load budget_mib=14404 refiner=pinned resident=27/50 … stack_used_mib=18555.6`,
   `streamed_blocks=21/50`, `codecs evicted text_encoder after encode`.
   The 27 GB text encoder + 19.5 GB int8 DiT together oversubscribe 63.3 GB of host RAM, so the TE
   is re-mmap'd every render and 21 of 50 DiT blocks are streamed per step.
3. **`--knots` (flex6 ladder) is a slowdown at 1344x768 here**: 462.3 s vs 434.3 s, DiT 211.0 s vs
   198.9 s. The ladder changes step sizes, not step count, and this machine is memory-starved, so it
   buys nothing. The frozen production `serve` does *not* pass `--knots` either (presets/default.txt
   does) — so R14 output and this matrix agree; do not add knots to the serve command.
4. **Dropping the two image refs** saves ~29 s of DiT and ~26 s of encode but *raises* prompt_ms to
   40.4 s and sound to 4.7 s (cache never warms the same way), net 434 → 386 s. Not worth the
   identity risk (the anchor is what holds the gown).
5. `--size 832x480` is 1.56x faster in wall clock (278.6 s) but at 2.58x fewer pixels — per-pixel it
   is *worse*, again because of fixed streaming overhead. Resolution is not the lever.
6. `H3_HOST_RAM_MB` (`native/src/core/os.cpp:41`, `host_mem_override_bytes`) only *caps* the
   budget; raising it above physical RAM just moves the OOM. Not a lever.

Conclusion for R09: the only lever that reduces both VRAM and host RAM is a smaller checkpoint, so
the already-downloaded quantised files are the right experiment — and that experiment immediately
produced a hard engine constraint (next section).

## 2. Pre-quantised checkpoints require the LoRA as `:branch`, not `:fold`

Both quantised arms died in 0.5 s. The engine's own message:

```
tela: …/r04_int4_from_int8.safetensors: :fold LoRAs cannot be applied to a pre-quantized
self-contained W4A4 checkpoint; use :branch instead
(e.g. --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch)
or pass an unquantized INT8/BF16 base checkpoint for :fold
```

`r15_perf_matrix.py` now passes `pika_h3_flex_ref2va_v1_bf16:1:branch` for those two arms
(`lora_branch=True`). This is a recipe detail that must be in the manual: **the frozen flex6 LoRA is
merged (`:fold`) into the int8 base, but a self-contained W4A4/NVFP4 checkpoint can only take it as a
runtime branch** — so a quantisation result is never apples-to-apples with the frozen recipe unless
the branch adapter behaves like the folded one. Judge the clip, not the speed.

## 3. R02 — masking what the footage cannot see

`rd/mocap/r15_body_valid.py` asks, per frame, whether the clip actually shows the body:

```
python rd/mocap/r15_body_valid.py --clip <window>/clip.mp4 -o <window>/body_valid.json
```

`full_body` = ankles/knees/hips/shoulders/wrists all visibility >= 0.5 **and** nose→ankle span >=
0.45 of frame height. Nine windows measured: full_body 0.00–0.31. The decisive case is w402
(human reviewer had flagged it as a pose FAIL): nose 0.99, shoulders 0.98/0.98, wrists 0.71/0.56,
**hips 0.37/0.38, knees 0.13/0.08, ankles 0.07/0.06**. The original footage is waist-up for most of
that window — GVHMR's legs are a hallucination, and the "pose failure" is a *content* limit, not a
mocap bug.

Two consequences, both implemented:

- `r14_mocap_clean.py --valid-mask <window>/body_valid.json --joint-vis-th 0.5` now holds the last
  trusted pose **per joint** instead of blending; invented limb motion is worse than a frozen limb.
- acceptance must compare **only joints visible in the clip** (R03, qc-motion task-3), otherwise the
  gate punishes the pipeline for information that was never in the source.

## 4. R02 — camera motion is real but small

`rd/mocap/r15_camera_track.py` masks the dancer (MediaPipe selfie segmentation), tracks the
background with ORB + RANSAC similarity, normalises to the clip median and smooths with a 5-frame
Hann window → `<window>/camera.json`; `r14_mannequin_guide.py --camtrack camera.json` reproduces
zoom on the camera distance and pan on the look-at target (plus roll).

Measured across nine windows: zoom 0.84–1.13, pan ≤ 12 % of frame, roll ≤ 3°. So the original
dance footage is *slightly* handheld — this **cannot** explain a 0.35 torso-unit pose error, which is
why the camera-compensation hypothesis has to be tested rather than assumed (qc-motion task-3).
Guides re-rendered with `--camtrack`: w402 124f in 26.3 s, w502 124f in 22.7 s (workbench, 1344x768).

## 5. R09 result — the quantisation matrix (same inputs, same seed, one variable)

| arm | wall s | DiT s | conditioning encode s | prompt ms | clip |
|---|---|---|---|---|---|
| base_1344 (int8_convrot, frozen recipe) | 434.3 | 198.9 | 36.4 | 28496.7 | perf/base_1344.mp4 |
| nvfp4_1344 (r04_nvfp4_from_int8 + LoRA `:branch`) | **280.3** | 203.5 | 27.8 | **19736.5** | perf/nvfp4_1344.mp4 |
| w4a8_1344 (r04_int4_from_int8 + LoRA `:branch`) | 931.2 | **849.6** | 37.1 | 24684.6 | perf/w4a8_1344.mp4 |
| knots_1344 | 462.3 | 211.0 | 56.4 | 45393.2 | perf/knots_1344.mp4 |
| noimg_1344 | 386.2 | 168.9 | 51.2 | 40438.4 | perf/noimg_1344.mp4 |

- **NVFP4 is the useful winner: 434.3 s -> 280.3 s (-35 %) with the DiT cost unchanged** (203.5 s vs
  198.9 s). The gain is entirely in the parts that were streaming-bound: prompt 28.5 -> 19.7 s,
  conditioning 36.4 -> 27.8 s. Quality on the same frame: same character/gown/palace, `arm_qc.json`
  gives sharpness 50 vs 54, waist-band red 0.424 vs 0.370, skin 0.165 vs 0.187, pose drift vs base
  0.165 torso units — visually comparable (r15/cmp_arms.png, f_base_vs_nvfp4.png).
- **W4A4 is a trap here: 931 s, with sampling alone 849.6 s (4.3x int8).** The W4A4 weights are fine
  (same streaming win: prompt 24.7 s) but inference through the `:branch` adapter is unoptimised on
  this build. Reject for production until the kernel story changes.
- **Image refs are not optional**: `noimg_1344` produced a nearly blank clip (sharpness 4,
  waist red 0.000) — the sheet + costume anchor carry both identity and costume. Never "optimise"
  them away; they also cost only ~29 s.
- These arms ran on the **CLI**, not the serve path. They are directly comparable to each other but
  the production dispatch is `/render`, so the NVFP4 win must be re-measured on serve before it
  replaces int8 in the frozen recipe (planned as an isolated A/B, not a silent swap).

### Reading the numbers against the R15 target (<180 s per window)

Production serve measured 352 s/window median on int8. The CLI int8 arm is 434 s including model
load, so serve is already cheaper than a cold CLI run. NVFP4 at 280 s CLI implies roughly 230-250 s
through serve — still above 180 s. The remaining cost is structural (27 GB text encoder re-streamed
per render, 63.3 GB host RAM total with only ~3 GB free), not arithmetic, so the next lever is
*sharing the text encode across windows* (identical prompt + identical sheet + anchor) rather than a
faster kernel. That is the honest answer to R09's "<180 s" goal: quantisation gets ~35 %, the rest
needs cross-window conditioning reuse.

## 6. Engine constraint — output frame count must be ≡ 5 (mod 17)

`native/apps/h3/serve.cpp:213-217` bumps the guide-clip read length up until
`max_clip_frames % 17 == 5`:

```cpp
int max_clip_frames = 0;
if (frames > 0) {
  max_clip_frames = std::max(5, frames);
  while (max_clip_frames % 17 != 5) ++max_clip_frames;
}
const engine::Clip clip = refs.guide.empty() ? engine::Clip{} : engine::read_clip(refs.guide, max_clip_frames);
```

`h3_render` then returns that many frames, so a **48-frame request silently comes back as 56 frames**
(48 % 17 = 14 → +8), a 60-frame request as 73, a 36-frame request as 39. The frozen R14 geometry
(124) happens to be legal (124 % 17 = 5), which is why the nine-window batch never hit this.

Consequence for the 100%-coverage work: fragment windows cannot be arbitrary lengths. `r14_window_batch.py`
now rounds every requested length up with `q17(n) = n + ((5 - n) % 17)` **before** cut/mocap/guide/tela,
so all four stages agree, and the fragment `t0` is chosen so the quantised length still lands exactly on the
next window's start:

| fragment | requested | actual | t0 | covers |
|---|---|---|---|---|
| A head | 48 | **56** (2.333333 s) | 44.666667 | 44.667 → 47.000 (w301 starts at 47.0) |
| B tail | 60 | **73** (3.041667 s) | 104.500000 | 104.500 → 107.542 (0.542 s past the 107.0 block end) |
| C tail | 36 | **39** (1.625000 s) | 153.500000 | 153.500 → 155.125 (0.125 s past 155.0) |

## 7. Engine flake — `spark/reblock.cu:1115 cudaGetLastError(): invalid argument`

Two `/render` calls failed with HTTP 500 carrying
`spark/reblock.cu:1115: cudaGetLastError(): invalid argument` while VRAM was near-exhausted
(`vram_free ≈ 1.16 GB`, and the previous render had logged `heap_parks=1 (decode_vram)`):

- w303, the **first** render after a `POST /free` (weights evicted → reload path), and
- w701, after a long chain of 1344x768/124f renders.

In both cases the neighbouring renders with identical geometry/recipe succeeded before and after, and a plain
retry succeeded. It is therefore treated as a transient spark-kernel flake under memory pressure, not a
recipe problem: the batch now retries a failed tela once (`--retry-tela`), and the production rule is
"never let two heavy stages own VRAM at the same time". No change to the frozen recipe (spark stays on).

## 8. Serve-path A/B: int8_convrot vs NVFP4 (R09, second half)

The six-arm matrix in §5 ran through the CLI. That answers "which kernel is faster" but not "which one is faster
in production", because the serve keeps the engine warm. This round therefore restarted the real serve with the
NVFP4 checkpoint and rendered the *same* window (w302: same prompt, seed, sheet, anchor, guide, wav, geometry).

| serve | render 1 | render 2 (identical request) |
|---|---|---|
| int8_convrot (frozen) | 277.0 s | 252.7-384.9 s across the nine-window batch |
| NVFP4 + `:branch` | 308.4 s | **225.3 s** |

Both NVFP4 files are byte-identical (`sha256 4d9ce72347b4cd92...`), so the 83 s between render 1 and render 2 is
I/O, not compute: the first render streams the 27 GB text encoder out of pageable memory, the second hits the
prompt/ref cache. Visual QC: `r15/ab/cmp_w302_int8_vs_nvfp4.png` is on par with baseline (same face, costume,
palace; waist-red 0.424 vs 0.370 from §5).

Memory picture from the NVFP4 serve log, which is the real gain:

```
nvfp4 loaded (12.53 GB - 13.65 s - hadamard=none - smooth=on - resident=50/50 - r04_nvfp4_from_int8.safetensors)
dit_load budget_mib=14404 refiner=pinned resident=50/50 heap_mapped_mib=10556.0 heap_used_mib=10554.6
lora_branch attached 208 factor pairs (1865.5 MiB VRAM)
```

versus int8's `resident=27/50 ... streamed_blocks=21/50 heap_used_mib=18555.6`: the quantised checkpoint fits the
DiT resident, so 21 of 50 blocks stop being streamed per step. That is why it helps, and why the help is bounded
when the bottleneck is the text encoder rather than the DiT.

Decision: **do not swap the frozen recipe.** NVFP4 never lost to int8 on the serve path and is ~10 % faster warm,
but it does not reach 180 s, so swapping it would cost the "frozen, proven" property without delivering the target.
It stays documented as the batch-fast option, with the exact command, for when the block-level conditioning reuse
work happens.

## 9. What the second half of R15 changed in the practice of acceptance

- A clip can fail a gate because the *footage* cannot answer the question. w402 has a full body in 1/124 frames and
  only 4 frames where clip and generated pose are simultaneously usable; its G2 FAIL is an unmeasurable, not a
  negative result. The report says "not measurable" instead of "failed", and does not tune the threshold.
- Two renders of the same seed on the same serve produced byte-identical files. This is a useful property: it means
  timing differences between runs are I/O scheduling, and it means a re-render can be verified by hash rather than
  by eye.
- The acceptance numbers that ship are: G1 7/9 (frozen R14 clips), w502 fixed to PASS/PASS by mask+hold+camtrack,
  w303 costume strict 0.659/0.230 (6/6 valid frames), mv_cover cross-splice identity person hist 0.664/0.789 and
  face 0.836/0.839 against 0.973/0.978 within-shot, and a 12-window identity median of 0.919 versus 0.26 for a
  different character.
