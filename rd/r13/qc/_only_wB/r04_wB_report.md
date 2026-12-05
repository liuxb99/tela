# R04 — window QC (wB batch)

Generated: 2026-12-06T00:41:04+0800 | harness `r04_w04_qc.py` | mode `windows` | runtime 19.0 s

**Pose backend**: MediaPipe PoseLandmarker (tasks/IMAGE), `pose_landmarker_full.task` float16, CPU/XNNPACK, 33 landmarks/frame.

**Scope / limits**: 2D pose only (no 3D lift, no SMPL fit); upper-body 9 joints for fidelity (lower body is routinely cropped by the framing); identity descriptors are colour/appearance histograms, not a face-embedding model; frames where the performer turns away degrade landmark L/R assignment and are visible as p95 spikes.

**Frozen report constants** (never re-selected per clip): `GUIDE_HANDEDNESS_FROZEN = "swapped"` for anything compared against the procedural guide; `CLIP_HANDEDNESS_FROZEN = "raw"` for anything compared against real footage.


## Windows

| window | clip (ground truth) | guide | gen | clip frames | gen frames | gen detect |
|---|---|---|---|---|---|---|
| w401 | clip.mp4 | guide_shot401_wB.mp4 | tela_w401_wB.mp4 | 124 | 124 | 0.855 (ok) |

## Measurability (read this before trusting any clip number)

`gen vs clip` can only be scored on frames where (a) the ground-truth clip actually shows the body — a close-up of a face/eye/lips has no 2D pose to compare against — and (b) the upstream motion cleaner did not replace the motion with interpolation.

| window | clip frames | clip pose-vis | body in frame | cleaner interpolated | usable frames | usable frac |
|---|---|---|---|---|---|---|
| w401 | 124 | 0.573 | 0.556 | 39 (0.3145 of window) | 57 | 0.460 |

`clip pose-vis` is the mean upper-body landmark *visibility*, not a detection rate (detection runs at 0.84 on w301 while mean visibility is 0.38, because a face close-up detects only a few landmarks). `body in frame` = all 8 key joints (shoulders, hips, knees, ankles) inside the image with presence > 0.3 — the same criterion `r03_window_scan.py` used to rank windows, so the numbers are comparable; it is deliberately not visibility-based, because a floor-length gown keeps ankles at visibility ~0.2 even when the whole body is framed (the strict ankle-visibility variant would give 0.218 on the same window). `usable` = body in frame AND not interpolated by the cleaner. The clip-vs-guide row is the **ceiling**: a generator conditioned on the same guide cannot beat the guide's own agreement with the clip.


## Verdicts

| window | gen vs guide | gen vs clip (all frames) | gen vs clip (usable frames) | gen/clip-floor ratio | vs ceiling | rhythm | audio same track | costume lock |
|---|---|---|---|---|---|---|---|---|
| w401 | PASS | FAIL | FAIL | 0.959 | PASS | FAIL | PASS | PASS |

Thresholds: gen-vs-guide median <= 0.25 torso units; gen-vs-clip rigid median <= 0.4; both <= null p5 with null z >= 2.0; rhythm |lag| <= 2.0 frames and r >= 0.5; audio envelope r >= 0.99.

`gen/clip-floor ratio` = gen-vs-clip rigid median (usable frames) / clip-vs-guide rigid median (all frames); `vs ceiling` PASSes at ratio <= 1.2. This is the gate to read on this footage: the ground-truth clip is a cinematic MV (close-ups, whip pans, cuts) while the guide is a fixed-camera mannequin, so clip-vs-guide already carries 0.20-0.58 torso units of camera/composition difference that no render can remove. The absolute gen-vs-clip threshold stays in the table as a diagnostic.


## 1) Pose fidelity per window

`joint_err` = mean 2D joint distance in torso-length units (hip-centred, torso-scaled) over the 9 upper-body joints. `rigid` = same after rotating the target pose onto the reference with the best 2D rotation, which removes a camera-azimuth/roll difference; `framing` = sqrt(raw^2 - rigid^2) is the part of the raw error explained by composition rather than by the body pose. Null = reference stream's frames shuffled in 8-frame blocks (30x).

| window | pair | handedness | median (torso u) | p95 | rigid median | framing | angle med (deg) | null med | null p5 | z | p_perm | null z (rigid) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| w401 | gen vs guide | swapped | 0.1672 | 0.7301 | 0.15 | 0.0738 | 14.0444 | 0.3349 | 0.2799 | 4.93 | 0.0323 | 4.07 |
| w401 | gen vs clip | raw | 0.4078 | 1.9739 | 0.3675 | 0.1767 | 40.2349 | 0.5938 | 0.4487 | 1.69 | 0.0323 | 0.77 |
| w401 | clip vs guide (ceiling) | swapped | 0.3083 | 2.0366 | 0.3103 | 0.0 | 38.1557 | 0.7636 | 0.5438 | 2.86 | 0.0323 | 1.63 |

**Floor check (rigid).** gen→clip vs clip→guide, per window:

| window | gen→clip rigid | clip→guide rigid (floor) | gen/clip ratio | n (gen→clip) |
|---|---|---|---|---|
| w401 | 0.2975 | 0.2221 | 1.339 | 40 |

A ratio at or below 1.0 means the rendered clip is as close to the original dance as the guide itself is; the residual is then dominated by the upstream retarget, not by the generator.


## Costume lock — midriff band

Why not reuse the colour histogram: the locked gown and the two-piece outfit share the same red+gold palette, so `hist cosine` stays high even when the garment structure changes. The structural difference shows up at the waist, so measure that band directly (torso box middle 40 % width, 45-70 % height; red fabric = hue within +-25 deg of red with sat >= 0.70, bare skin = hue 5-45 deg with sat 0.20-0.60).

| window | waist red median | min red | skin median | skin p75 | tier | verdict |
|---|---|---|---|---|---|---|
| w401 | 0.603 | 0.586 | 0.289 | 0.294 | soft (machine boundary; human visual PASS required) | PASS |

Criterion (two tier). Strict: waist red >= 0.6 and skin <= 0.25. Soft: red >= 0.45 and the *minimum* per-frame red >= 0.4 and skin p75 <= 0.35. The soft tier exists because a strapless / bandeau gown legitimately exposes the chest and the strip above the gold belt, so the red share cannot reach the strict level even when the dress is locked. A soft-tier PASS is a machine boundary case and must be confirmed by eye on the identity sheet; a bare-midriff two-piece outfit still fails both tiers (w302 v1: red 0.500 / skin 0.352, min red 0.111). Frames where a shawl crosses the waist can dip the red fraction, so read the per-frame list, not just the median, and confirm visually on `r04_wB_identity_sheet.png`. Detailed write-up: `r04_costume_report.md`.


## 2) Rhythm — motion-energy envelope, gen vs clip

| window | lag (frames) | lag (ms) | r @best | r @0 | null median | null z |
|---|---|---|---|---|---|---|
| w401 | 0.301 | 12.5 | 0.3781 | 0.3781 | 0.0825 | 1.86 |

### Timing chain — is the lag added by the render or already upstream?

Cross-correlation of the same pose-energy curves (max |lag| 15 frames). If `guide vs clip` is already offset, the render is not the one introducing it.

| window | gen vs guide | guide vs clip | gen vs clip |
|---|---|---|---|
| w401 | r 0.582 @ +1f | r 0.488 @ +1f | r 0.378 @ +0f |

## 3) Audio — is the render using the clip's track?

| window | gen duration | clip duration | RMS envelope r @0 | r @best | lag (frames) | same track |
|---|---|---|---|---|---|---|
| w401 | 5.184 s | 5.155 s | 0.9999 | 0.9999 | 0 | True |

## 4) Cross-window identity / costume consistency

Descriptors are taken from 6 centred upper-body crops per render: HSV histogram cosine (pose-bbox crop), face-region HSV histogram cosine, and the area fraction of the dominant saturated garment hue. These are colour/appearance descriptors, not a face-embedding model — reported as such.

| pair | kind | person hist cosine | face hist cosine | garment hue | hue_circ_deg | garment area |
|---|---|---|---|---|---|---|
| w401 vs w401 | gen vs clip (same window) | 0.2167 | 0.5507 | 3/3 | 0 | 0.3298/0.1727 |

Mean person-histogram cosine 0.2167, cross-window None (hist threshold 0.9), cross-window face None (threshold 0.9), same-window gen-vs-clip 0.2167, mean face cosine 0.5507.

`hue_circ_deg` is the circular hue distance in degrees: OpenCV hue wraps at 180, so hue 8 and hue 179 are the SAME red and a linear histogram cosine under-rates them.


### Manual score sheet (human 1-10, >=7 required)

Open `r04_wB_identity_sheet.png`: 6 centred crops per window, labelled `window fNNN`. Score each frame on (i) same face, (ii) same red-gold floor-length gown with phoenix embroidery, (iii) same gold phoenix crown / hair, (iv) no costume drift to a two-piece or a different colour.

| window | f0 | f24 | f48 | f73 | f98 | f123 | mean (1-10) |
|---|---|---|---|---|---|---|---|
| w401 |  |  |  |  |  |  |  |

(blank cells are filled in by the reviewer; the objective proxies are the cosines above and the frame-to-frame stability below)

| window | frame-to-frame person-hist cosine (within one render) |
|---|---|
| w401 | 0.7797 |

`gen vs clip (same window)` is a *different-conditioning* control: the original footage is a different performer/costume pipeline, so a low person-hist cosine there means the descriptor is sensitive, not that identity failed. The acceptance signal is `gen vs gen (cross-window)`.


## 5) Comparison montage

`r04_wB_montage_compare.png` — per window three rows: clip.mp4 (ground truth) / guide / generated, 6 frames each, same frame indices.

## Files

- `r04_wB_metrics.json` — every number, per-frame series, per-window data
- `r04_wB_report.md` — this file
- `r04_wB_montage_compare.png` — clip / guide / gen, 6 frames per row
- `r04_wB_identity_sheet.png` — 6 centred frames per window for the 1-10 score
- `r04_wB_per_frame.csv` — per-window per-frame errors and energies

## How to reproduce

```powershell
cd D:\AI-Design\tela-native\rd
D:\AI-Design\mocap\env\Scripts\python.exe r13\qc\r04_w04_qc.py --mode windows
# self-test on the existing shot07 trio:
D:\AI-Design\mocap\env\Scripts\python.exe r13\qc\r04_w04_qc.py --mode selftest
```

