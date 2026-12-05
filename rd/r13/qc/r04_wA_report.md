# R04 — window QC (wA batch)

Generated: 2026-12-06T01:31:30+0800 | harness `r04_w04_qc.py` | mode `windows` | runtime 56.5 s

**Pose backend**: MediaPipe PoseLandmarker (tasks/IMAGE), `pose_landmarker_full.task` float16, CPU/XNNPACK, 33 landmarks/frame.

**Scope / limits**: 2D pose only (no 3D lift, no SMPL fit); upper-body 9 joints for fidelity (lower body is routinely cropped by the framing); identity descriptors are colour/appearance histograms, not a face-embedding model; frames where the performer turns away degrade landmark L/R assignment and are visible as p95 spikes.

**Left/right convention** (`HANDEDNESS = "auto"`): the procedural guide is rendered from a camera whose azimuth differs per batch, so the anatomical L/R can land on either side of the image (measured: block A guide is mirrored vs the render, block C guide is not — w301 swapped 0.103 vs raw 1.02; w501 raw 0.204 vs swapped 0.770). The convention is therefore treated as a nuisance parameter: the pair takes the lower-median convention and **every null replicate applies the same min-selection**, so the z-score is not inflated by the 2-way choice.


## Windows

| window | clip (ground truth) | guide | gen | clip frames | gen frames | gen detect |
|---|---|---|---|---|---|---|
| w301 | clip.mp4 | guide_shot301_wA.mp4 | tela_w301_wA.mp4 | 124 | 124 | 0.79 (ok) |
| w302 | clip.mp4 | guide_shot302_wA.mp4 | tela_w302_wA.mp4 | 124 | 124 | 0.734 (ok) |
| w303 | clip.mp4 | guide_shot303_wA.mp4 | tela_w303_wA.mp4 | 124 | 124 | 0.887 (ok) |

## Measurability (read this before trusting any clip number)

`gen vs clip` can only be scored on frames where (a) the ground-truth clip actually shows the body — a close-up of a face/eye/lips has no 2D pose to compare against — and (b) the upstream motion cleaner did not replace the motion with interpolation.

| window | clip frames | clip pose-vis | body in frame | cleaner interpolated | usable frames | usable frac |
|---|---|---|---|---|---|---|
| w301 | 124 | 0.379 | 0.508 | 35 (0.2823 of window) | 49 | 0.395 |
| w302 | 124 | 0.282 | 0.427 | 38 (0.3065 of window) | 38 | 0.306 |
| w303 | 124 | 0.355 | 0.597 | 56 (0.4516 of window) | 38 | 0.306 |

`clip pose-vis` is the mean upper-body landmark *visibility*, not a detection rate (detection runs at 0.84 on w301 while mean visibility is 0.38, because a face close-up detects only a few landmarks). `body in frame` = all 8 key joints (shoulders, hips, knees, ankles) inside the image with presence > 0.3 — the same criterion `r03_window_scan.py` used to rank windows, so the numbers are comparable; it is deliberately not visibility-based, because a floor-length gown keeps ankles at visibility ~0.2 even when the whole body is framed (the strict ankle-visibility variant would give 0.145 on the same window). `usable` = body in frame AND not interpolated by the cleaner. The clip-vs-guide row is the **ceiling**: a generator conditioned on the same guide cannot beat the guide's own agreement with the clip.


## Verdicts

| window | gen vs guide | gen vs clip (all frames) | gen vs clip (usable frames) | gen/clip-floor ratio | vs ceiling | rhythm | audio same track | costume lock |
|---|---|---|---|---|---|---|---|---|
| w301 | PASS | FAIL | FAIL | 0.726 | PASS | FAIL | PASS | PASS |
| w302 | PASS | PASS | FAIL | 0.838 | PASS | FAIL | PASS | PASS |
| w303 | PASS | FAIL | FAIL | 0.879 | PASS | FAIL | PASS | PASS |

Thresholds: gen-vs-guide median <= 0.25 torso units; gen-vs-clip rigid median <= 0.4; both <= null p5 with null z >= 2.0; rhythm |lag| <= 2.0 frames and r >= 0.5; audio envelope r >= 0.99.

`gen/clip-floor ratio` = gen-vs-clip rigid median (usable frames) / clip-vs-guide rigid median (all frames); `vs ceiling` PASSes at ratio <= 1.2. This is the gate to read on this footage: the ground-truth clip is a cinematic MV (close-ups, whip pans, cuts) while the guide is a fixed-camera mannequin, so clip-vs-guide already carries 0.20-0.58 torso units of camera/composition difference that no render can remove. The absolute gen-vs-clip threshold stays in the table as a diagnostic.


## 1) Pose fidelity per window

`joint_err` = mean 2D joint distance in torso-length units (hip-centred, torso-scaled) over the 9 upper-body joints. `rigid` = same after rotating the target pose onto the reference with the best 2D rotation, which removes a camera-azimuth/roll difference; `framing` = sqrt(raw^2 - rigid^2) is the part of the raw error explained by composition rather than by the body pose. Null = reference stream's frames shuffled in 8-frame blocks (30x).

| window | pair | handedness | median (torso u) | p95 | rigid median | framing | angle med (deg) | null med | null p5 | z | p_perm | null z (rigid) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| w301 | gen vs guide | swapped | 0.149 | 0.3894 | 0.1315 | 0.07 | 20.1767 | 0.3228 | 0.2707 | 5.17 | 0.0323 | 5.32 |
| w301 | gen vs clip | raw | 0.6226 | 1.248 | 0.4602 | 0.4194 | 51.5582 | 0.4515 | 0.3514 | -2.7 | 1.0 | -1.66 |
| w301 | clip vs guide (ceiling) | swapped | 0.4423 | 0.8607 | 0.4446 | 0.0 | 52.2531 | 0.4671 | 0.362 | 0.2 | 0.3871 | -0.42 |
| w302 | gen vs guide | swapped | 0.1474 | 0.6168 | 0.1158 | 0.0913 | 45.7576 | 0.5051 | 0.4065 | 5.52 | 0.0323 | 5.05 |
| w302 | gen vs clip | raw | 1.5151 | 1.8067 | 0.3726 | 1.4685 | 65.2458 | 1.243 | 0.9713 | -1.85 | 1.0 | 2.19 |
| w302 | clip vs guide (ceiling) | swapped | 1.4429 | 1.7831 | 0.4979 | 1.3543 | 72.643 | 1.1314 | 0.6741 | -1.1 | 0.871 | 0.51 |
| w303 | gen vs guide | swapped | 0.229 | 0.8104 | 0.2237 | 0.0488 | 24.5726 | 0.4519 | 0.4139 | 7.25 | 0.0323 | 6.06 |
| w303 | gen vs clip | raw | 0.6391 | 1.2299 | 0.4737 | 0.429 | 59.8033 | 0.5895 | 0.5163 | -0.92 | 0.7097 | -0.76 |
| w303 | clip vs guide (ceiling) | swapped | 1.0391 | 1.3925 | 0.5328 | 0.8921 | 63.5311 | 0.7431 | 0.5566 | -2.59 | 1.0 | 0.09 |

**Floor check (rigid).** gen→clip vs clip→guide, per window:

| window | gen→clip rigid | clip→guide rigid (floor) | gen/clip ratio | n (gen→clip) |
|---|---|---|---|---|
| w301 | 0.323 | 0.2914 | 1.108 | 17 |
| w302 | 0.4172 | 0.7292 | 0.572 | 7 |
| w303 | 0.4682 | 0.4432 | 1.056 | 18 |

A ratio at or below 1.0 means the rendered clip is as close to the original dance as the guide itself is; the residual is then dominated by the upstream retarget, not by the generator.


## Costume lock — midriff band

Why not reuse the colour histogram: the locked gown and the two-piece outfit share the same red+gold palette, so `hist cosine` stays high even when the garment structure changes. The structural difference shows up at the waist, so measure that band directly (torso box middle 40 % width, 45-70 % height; red fabric = hue within +-25 deg of red with sat >= 0.70, bare skin = hue 5-45 deg with sat 0.20-0.60).

| window | waist red median | min red | skin median | skin p75 | valid frames | invalid frames | tier | verdict |
|---|---|---|---|---|---|---|---|---|
| w301 | 0.679 | 0.647 | 0.14 | 0.182 | 6/6 | none | strict | PASS |
| w302 | 0.708 | 0.589 | 0.129 | 0.184 | 6/6 | none | strict | PASS |
| w303 | 0.508 | 0.489 | 0.304 | 0.323 | 6/6 | none | soft (machine boundary; human visual PASS required) | PASS |

Criterion (two tier, valid frames only). Strict: waist red >= 0.6 and skin <= 0.25. Soft: red >= 0.45 and the *minimum* per-frame red >= 0.4 and skin p75 <= 0.35. The soft tier exists because a strapless / bandeau gown legitimately exposes the chest and the strip above the gold belt, so the red share cannot reach the strict level even when the dress is locked. A soft-tier PASS is a machine boundary case and must be confirmed by eye on the identity sheet; a bare-midriff two-piece outfit still fails both tiers (w302 v1: red 0.500 / skin 0.352, min red 0.111). **Measurement validity guard**: a sampled frame is excluded (and listed above) when red+skin < 0.50 (the band landed on background/shadow, typically with both arms raised — w503 f98 measured red = skin = 0.000) or when the pose band collapses below 3 % of the image. Without this guard those frames were reported as `breach` even though the gown was intact, so the verdict counts only valid frames and reports how many survived. Confirm visually on `r04_wA_identity_sheet.png`. Detailed write-up: `r04_costume_report.md`.


## 2) Rhythm — motion-energy envelope, gen vs clip

| window | lag (frames) | lag (ms) | r @best | r @0 | null median | null z |
|---|---|---|---|---|---|---|
| w301 | -1.521 | -63.4 | 0.4639 | 0.4625 | 0.0621 | 2.47 |
| w302 | 12.0 | 500.0 | 0.2268 | 0.1038 | -0.0452 | 1.28 |
| w303 | 12.0 | 500.0 | 0.1787 | -0.1496 | -0.0473 | -0.57 |

### Timing chain — is the lag added by the render or already upstream?

Cross-correlation of the same pose-energy curves (max |lag| 15 frames). If `guide vs clip` is already offset, the render is not the one introducing it.

| window | gen vs guide | guide vs clip | gen vs clip |
|---|---|---|---|
| w301 | r 0.442 @ +0f | r 0.249 @ +0f | r 0.464 @ -2f |
| w302 | r 0.45 @ -4f | r 0.113 @ +10f | r 0.254 @ +13f |
| w303 | r 0.331 @ +6f | r 0.32 @ +3f | r 0.179 @ +12f |

## 3) Audio — is the render using the clip's track?

| window | gen duration | clip duration | RMS envelope r @0 | r @best | lag (frames) | same track |
|---|---|---|---|---|---|---|
| w301 | 5.184 s | 5.155 s | 0.9991 | 0.9991 | 0 | True |
| w302 | 5.184 s | 5.155 s | 0.9999 | 0.9999 | 0 | True |
| w303 | 5.184 s | 5.155 s | 0.9999 | 0.9999 | 0 | True |

## 4) Cross-window identity / costume consistency

Descriptors are taken from 6 centred upper-body crops per render: HSV histogram cosine (pose-bbox crop), face-region HSV histogram cosine, and the area fraction of the dominant saturated garment hue. These are colour/appearance descriptors, not a face-embedding model — reported as such.

| pair | kind | person hist cosine | face hist cosine | garment hue | hue_circ_deg | garment area |
|---|---|---|---|---|---|---|
| w301 vs w302 | gen vs gen (cross-window) | 0.9019 | 0.8558 | 179/0 | 2 | 0.3096/0.2529 |
| w301 vs w303 | gen vs gen (cross-window) | 0.701 | 0.7749 | 179/177 | 4 | 0.3096/0.1972 |
| w302 vs w303 | gen vs gen (cross-window) | 0.7355 | 0.781 | 0/177 | 6 | 0.2529/0.1972 |
| w301 vs w301 | gen vs clip (same window) | 0.281 | 0.4119 | 179/9 | 20 | 0.3096/0.3589 |
| w302 vs w302 | gen vs clip (same window) | 0.3881 | 0.2785 | 0/4 | 8 | 0.2529/0.2778 |
| w303 vs w303 | gen vs clip (same window) | 0.1165 | 0.1362 | 177/9 | 24 | 0.1972/0.3843 |

Mean person-histogram cosine 0.5207, cross-window 0.7795 (hist threshold 0.9), cross-window face 0.8039 (threshold 0.9), same-window gen-vs-clip 0.2619, mean face cosine 0.5397.

`hue_circ_deg` is the circular hue distance in degrees: OpenCV hue wraps at 180, so hue 8 and hue 179 are the SAME red and a linear histogram cosine under-rates them.


### Manual score sheet (human 1-10, >=7 required)

Open `r04_wA_identity_sheet.png`: 6 centred crops per window, labelled `window fNNN`. Score each frame on (i) same face, (ii) same red-gold floor-length gown with phoenix embroidery, (iii) same gold phoenix crown / hair, (iv) no costume drift to a two-piece or a different colour.

| window | f0 | f24 | f48 | f73 | f98 | f123 | mean (1-10) |
|---|---|---|---|---|---|---|---|
| w301 |  |  |  |  |  |  |  |
| w302 |  |  |  |  |  |  |  |
| w303 |  |  |  |  |  |  |  |

(blank cells are filled in by the reviewer; the objective proxies are the cosines above and the frame-to-frame stability below)

| window | frame-to-frame person-hist cosine (within one render) |
|---|---|
| w301 | 0.8771 |
| w302 | 0.6252 |
| w303 | 0.799 |

`gen vs clip (same window)` is a *different-conditioning* control: the original footage is a different performer/costume pipeline, so a low person-hist cosine there means the descriptor is sensitive, not that identity failed. The acceptance signal is `gen vs gen (cross-window)`.


## 5) Comparison montage

`r04_wA_montage_compare.png` — per window three rows: clip.mp4 (ground truth) / guide / generated, 6 frames each, same frame indices.

## Files

- `r04_wA_metrics.json` — every number, per-frame series, per-window data
- `r04_wA_report.md` — this file
- `r04_wA_montage_compare.png` — clip / guide / gen, 6 frames per row
- `r04_wA_identity_sheet.png` — 6 centred frames per window for the 1-10 score
- `r04_wA_per_frame.csv` — per-window per-frame errors and energies

## How to reproduce

```powershell
cd D:\AI-Design\tela-native\rd
D:\AI-Design\mocap\env\Scripts\python.exe r13\qc\r04_w04_qc.py --mode windows
# self-test on the existing shot07 trio:
D:\AI-Design\mocap\env\Scripts\python.exe r13\qc\r04_w04_qc.py --mode selftest
```

