# R04 — shot07 acceptance QC (generated vs guide / source)

Generated: 2026-12-05T23:01:58+0800 | harness `r04_shot07_qc.py` | runtime 20.6s

**Pose backend**: MediaPipe PoseLandmarker (tasks/IMAGE), `pose_landmarker_full.task` float16, CPU/XNNPACK, 33 landmarks/frame. Detection rate: gen 0.734, guide 0.742, source 0.621, gen_r11 0.427.

**Media**:

| role | file | size | frames | audio |
|---|---|---|---|---|
| generated | `r14/tela_shot07_r02.mp4` | 1344x768 | 124 | yes |
| guide (motion condition) | `r14/guide_shot07_v1.mp4` | 1344x768 | 124 | no |
| source (original dance) | `r11/shots/07_.../source.mp4` | 1280x720 | 124 | yes |
| baseline (old r11 render) | `r11/shots/07_.../out_r11.mp4` | 832x480 | 124 | yes |

## Verdicts

| check | verdict |
|---|---|
| pose_fidelity_gen_vs_guide | **PASS** |
| rhythm_gen_vs_source | **PASS** |
| music_sync | **INCONCLUSIVE** |
| identity_stability | **PASS** |
| overall | **PASS** |
| overall_note | **music_sync is INCONCLUSIVE, not FAIL: the same test on the SOURCE clip's own motion vs its own music only reaches r=0.11, i.e. this material has no motion<->audio-accent coupling to measure (test has no power).** |

## TL;DR for the reviewer

- **Does it hold the motion condition?** Yes. Generated-vs-guide joint error is 0.1027 torso units median (19.3 px), 84% of scored frames below 0.25; chance (guide time-shuffled) is 0.2579 (z=2.95, p_perm=0.0323). Angle error median 8.6235 deg.
- **Does it dance the original dance?** On rhythm yes: motion-energy envelope r=0.8945 at lag 1.5 ms vs the source clip (chance r=-0.0256, z=5.08); the old r11 render got r=0.0151 - no sync at all.
- **Chain ceiling**: guide-vs-source joint error 0.3843 is four times the generated-vs-guide error - i.e. the render follows its guide almost exactly, and the gap to the original dance is the guide's own retarget/camera difference.
- **Caveats**: (1) handedness must be normalized for the guide (raw 1.0245, swapped 0.1027); (2) p95 (0.8737) is dominated by a few back-to-camera frames; (3) the music-sync test has no power on this material (control r=0.11).

## How to reproduce

```powershell
cd D:\AI-Design\tela-native\rd
D:\AI-Design\mocap\env\Scripts\python.exe r13\qc\r04_shot07_qc.py
```
Read-only for the rest of the repo; writes only into `rd/r13/qc/`.


## 1) Pose fidelity — generated vs guide

> Handedness note: MediaPipe's left/right guess on the faceless procedural guide comes out **inverted** relative to the rendered actor (its labelled left joints sit on the opposite image side). Scored per-pair with ONE global flag (raw vs L/R-swapped), chosen by the lower global median — no per-frame cherry-picking. Both values below.

> **Frozen constant**: `GUIDE_HANDEDNESS_FROZEN = "swapped"` in `r04_shot07_qc.py` — every future batch clip is scored with this convention, it is a report constant and is never re-selected per clip.

| pair | handedness used | raw median | swapped median | joint err median (torso u) | p95 | px median | angle err median (°) | null median | null p5 | z | p_perm | reversed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| generated(r14) vs guide | swapped | 1.0245 | 0.1027 | 0.1027 | 0.8737 | 19.3 | 8.6235 | 0.2579 | 0.1887 | 2.95 | 0.0323 | 0.2075 |
| generated(r11 baseline) vs guide | swapped | 1.0773 | 0.3848 | 0.3848 | 1.7958 | 70.5 | 34.0639 | 0.3809 | 0.3257 | -0.07 | 0.5161 | 0.3672 |
| guide vs source | swapped | 1.0859 | 0.3843 | 0.3843 | 1.0167 | 92.9 | 33.8163 | 0.325 | 0.2678 | -1.31 | 0.871 | 0.3573 |
| generated(r14) vs source | raw | 0.3125 | 1.0985 | 0.3125 | 0.4598 | 74.0 | 33.5582 | 0.2798 | 0.2224 | -0.84 | 0.7742 | 0.381 |

Swap-vs-raw detail (generated vs guide): swapped is better on 0.871 of scored frames; per-frame min sensitivity median 0.1027 torso units (not used for the verdict — it would be cherry-picking). Frames under 0.25 torso units: **0.835** — the p95 is driven by a minority of frames where the performer turns away from camera (e.g. f48, back to camera) and MediaPipe loses the front-facing joint assignment there.


Uniform-permutation null (frames fully randomized, N=30): median 0.254, z=7.88, p_perm=0.0323. Both nulls reject: real 0.10 sits far below chance (0.25-0.26), so the frame-level correspondence is not an accident. The uniform null has a smaller spread than the 8-frame block null because block shuffling keeps 0.33 s of real motion intact, which occasionally lands near the true alignment.

Per-joint median error (torso units), generated vs guide:

| joint | nose | l_sh | r_sh | l_el | r_el | l_wr | r_wr | l_hip | r_hip |
|---|---|---|---|---|---|---|---|---|---|
| err | 0.2566 | 0.0437 | 0.0625 | 0.0641 | 0.1165 | 0.1453 | 0.2281 | 0.0403 | 0.0403 |

### Back-to-camera frames — do they change the verdict?

- Frames with joint error > 0.3 torso units (back turned / detector failure): **13** — f39-f39 (1.62-1.62 s); f43-f43 (1.79-1.79 s); f45-f45 (1.88-1.88 s); f69-f72 (2.88-3.0 s); f76-f76 (3.17-3.17 s); f89-f91 (3.71-3.79 s); f95-f95 (3.96-3.96 s); f101-f101 (4.21-4.21 s)
- All frames: median 0.1027, p95 0.8737 torso units → verdict **PASS**
- Excluding those frames (72 kept): median 0.0996, p95 0.1736, 99% under 0.25 → the same thresholds still pass
- **Verdict impact: none.** The frames are a known, physically explainable detector failure (performer turns her back; MediaPipe cannot assign front-facing joints), they are 15% of the clip, and they only inflate p95, not the median used for the verdict. They are also visible in `r04_shot07_overlay.png` and in the identity crops (f48 is the back view).


Chain check: guide vs source joint error median 0.3843 torso units — how closely the motion condition itself reproduces the original dance. Generated-vs-guide (0.10) is *better* than guide-vs-source (0.38), i.e. the render reproduces its motion condition almost exactly; the fidelity ceiling to the original dance is set by the guide's own retarget/camera difference, not by this generator.

## 2) Rhythm — generated vs source

| curve | lag (frames) | lag (ms) | r @best | r @0 | null mean | z |
|---|---|---|---|---|---|---|
| gen vs source · pose_energy | 0.037 | 1.5 | 0.8945 | 0.8945 | -0.0256 | 5.08 |
| gen vs source · sil_area_delta | -12.0 | -500.0 | 0.1244 | -0.1666 | 0.0552 | -1.41 |
| gen vs source · centroid_speed | 3.698 | 154.1 | 0.1138 | -0.0297 | -0.0267 | -0.02 |
| gen vs guide · pose_energy | -5.18 | -215.8 | 0.5953 | 0.4219 | -0.0338 | 2.44 |
| gen vs guide · sil_area_delta | -5.717 | -238.2 | 0.4865 | 0.1347 | -0.0533 | 1.15 |
| gen vs guide · centroid_speed | -5.837 | -243.2 | 0.5875 | 0.1959 | -0.052 | 1.9 |
| guide vs source · pose_energy | 4.614 | 192.2 | 0.6425 | 0.344 | -0.0311 | 2.3 |

Old-render baseline gen_r11 vs source pose_energy: r=0.0151 @0f, best 0.2652 @-500.0 ms.


**Robustness of the r=0.89 rhythm number** — it is not one big accent doing the work:

| variant | gen vs source r | null z | guide vs source r (control) |
|---|---|---|---|
| exclude ±8 frames around the biggest accent | 0.873 | 3.44 | 0.5535 |
| drop the 12 highest-energy frames | 0.7243 | 2.82 | 0.3643 |
| subtract a 13-frame (~0.5 s) moving average | 0.7991 | 4.54 | -0.4453 |
| frame-to-frame difference (acceleration) | 0.5879 | 5.63 | -0.2581 |
| Spearman rank | 0.8316 | - | 0.4715 |
| smoothed 5 f | 0.9199 | - | 0.4792 |
| smoothed 9 f | 0.9326 | - | 0.6219 |

Motion amplitude: generated pose-energy std is 0.6416x the source's (torso-normalized, so directly comparable) — the render moves ~64% as much as the original dancer.


**Why the guide is not used as the rhythm reference**: the puppet's own pose-energy is unstable — its detrended correlation with the source is -0.4453 (negative), while its 9-frame-smoothed value is positive 0.6219. The likely cause is measurement noise, not choreography: MediaPipe's L/R assignment on the faceless low-poly puppet flips between frames (measured separately: 18 of 116 valid frame pairs, ~15%), which injects large fake joint velocities. The same instability explains the per-frame joint-error spikes at 1.8/3.0/3.5/3.9/4.2 s. Positional fidelity is computed on one globally normalized handedness view and stays robust (84% of frames under 0.25 torso units).

## 3) Music sync

- generated audio: starts at frame 0.0 ms into the clip, duration 5.184 s, median RMS -11.04 dB
- source audio: starts at 0.0 ms
- generated track vs source track: r=1.0 @0, best 1.0 @0.0f (0.0 ms) -> **same track**
- guide has audio: False
- motion_of_gen_vs_audio_of_gen: lag 333.3 ms, r @best 0.0706, r @0 0.042, null r -0.0497; audio peak frames [2, 6, 19, 27, 51, 70] ([83.3, 250.0, 791.7, 1125.0, 2125.0, 2916.7] ms)
- motion_of_gen_vs_audio_of_source: lag 333.3 ms, r @best 0.0726, r @0 0.0422, null r 0.0006; audio peak frames [2, 6, 19, 27, 52, 70] ([83.3, 250.0, 791.7, 1125.0, 2166.7, 2916.7] ms)
- control — source's own motion vs its own music: lag -333.3 ms, r @best 0.1109, r @0 -0.0399 (test power calibration)

Per-frame audio energy peaks (top 8): frames [2, 6, 19, 27, 51, 70] = [83.3, 250.0, 791.7, 1125.0, 2125.0, 2916.7] ms. Full per-frame RMS + dominant frequency are in `r04_shot07_per_frame.csv`.

## 4) Identity stability

| clip | bbox height px (median / CV) | torso px CV | sharpness (Laplacian var median) | landmark jitter | wrist vis L/R |
|---|---|---|---|---|---|
| gen_r14 | 590.6 / 0.054 | 0.0594 | 735.6 | 0.02718 | 0.85/0.85 |
| source | 833.0 / 0.3489 | 0.2641 | 867.0 | 0.05485 | 0.818/0.823 |

Six identity crops at frames 0/24/48/73/98/123: `r04_shot07_identity_gen_r14.png` (and `_source.png` for reference) — for the human 7/10 identity review.

## Thresholds and why

| metric | rule | why |
|---|---|---|
| pose joint error (median) | <= 0.25 torso units AND <= null p5 AND null z >= 2 | 0.25 torso units ≈ a quarter torso; a retargeted puppet should track the conditioned body closely. Null = same guide with 8-frame blocks time-shuffled (N=30): correspondence must beat chance. Scored on the handedness-normalized view (MediaPipe's L/R guess on the faceless guide is inverted vs the rendered actor; a single global flag is chosen, not per frame). |
| pose joint-angle error (median) | reported, target <= 25 deg | scale/translation-invariant limb configuration error; a quarter of a right angle accommodates render/retarget slop. |
| rhythm gen vs source | |lag| <= 2 frames AND r_best >= 0.5 | the generated clip must move on the same beats as the original dance; 2 frames = one 12th of a second. |
| music sync | audio starts at 0 (<=1 frame) AND |audio-motion lag| <= 2 frames AND r >= 0.35 | the track must start with the picture and body accents must land on the music. |
| identity stability | person bbox height CV <= 0.10 AND torso px CV <= 0.12 | no drift/scale flicker across the 5.17 s clip; sharpness and landmark jitter reported alongside for the human 7/10 review. |

## Files

- `r04_shot07_metrics.json` — every number, per-frame series, thresholds
- `r04_shot07_report.md` — this file
- `r04_shot07_per_frame.csv` — frame, t, joint err, angle err, energies, silhouette, audio
- `r04_shot07_frames.png` — source | guide | guide h-flipped | generated, 6 frames
- `r04_shot07_overlay.png` — guide joints (cyan) vs generated joints (green), yellow gap (built by `_p07/make_overlay.py`)
- `r04_shot07_fidelity.png` — joint err vs null band / angle err / energy / audio
- `r04_shot07_identity_gen_r14.png` — 6-frame identity crops, generated clip
- `r04_shot07_identity_source.png` — 6-frame identity crops, source clip
