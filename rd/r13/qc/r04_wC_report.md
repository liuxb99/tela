# R04 — window QC (wC batch)

Generated: 2026-12-06T01:36:11+0800 | harness `r04_w04_qc.py` | mode `windows` | runtime 56.4 s

**Pose backend**: MediaPipe PoseLandmarker (tasks/IMAGE), `pose_landmarker_full.task` float16, CPU/XNNPACK, 33 landmarks/frame.

**Scope / limits**: 2D pose only (no 3D lift, no SMPL fit); upper-body 9 joints for fidelity (lower body is routinely cropped by the framing); identity descriptors are colour/appearance histograms, not a face-embedding model; frames where the performer turns away degrade landmark L/R assignment and are visible as p95 spikes.

**Left/right convention** (`HANDEDNESS = "auto"`): the procedural guide is rendered from a camera whose azimuth differs per batch, so the anatomical L/R can land on either side of the image (measured: block A guide is mirrored vs the render, block C guide is not — w301 swapped 0.103 vs raw 1.02; w501 raw 0.204 vs swapped 0.770). The convention is therefore treated as a nuisance parameter: the pair takes the lower-median convention and **every null replicate applies the same min-selection**, so the z-score is not inflated by the 2-way choice.


## Windows

| window | clip (ground truth) | guide | gen | clip frames | gen frames | gen detect |
|---|---|---|---|---|---|---|
| w501 | clip.mp4 | guide_shot501_wC.mp4 | tela_w501_wC.mp4 | 124 | 124 | 0.871 (ok) |
| w502 | clip.mp4 | guide_shot502_wC.mp4 | tela_w502_wC.mp4 | 124 | 124 | 0.726 (ok) |
| w503 | clip.mp4 | guide_shot503_wC.mp4 | tela_w503_wC.mp4 | 124 | 124 | 0.879 (ok) |

## Measurability (read this before trusting any clip number)

`gen vs clip` can only be scored on frames where (a) the ground-truth clip actually shows the body — a close-up of a face/eye/lips has no 2D pose to compare against — and (b) the upstream motion cleaner did not replace the motion with interpolation.

| window | clip frames | clip pose-vis | body in frame | cleaner interpolated | usable frames | usable frac |
|---|---|---|---|---|---|---|
| w501 | 124 | 0.581 | 0.468 | 25 (0.2016 of window) | 39 | 0.315 |
| w502 | 124 | 0.282 | 0.460 | 72 (0.5806 of window) | 23 | 0.185 |
| w503 | 124 | 0.290 | 0.460 | 38 (0.3065 of window) | 42 | 0.339 |

`clip pose-vis` is the mean upper-body landmark *visibility*, not a detection rate (detection runs at 0.84 on w301 while mean visibility is 0.38, because a face close-up detects only a few landmarks). `body in frame` = all 8 key joints (shoulders, hips, knees, ankles) inside the image with presence > 0.3 — the same criterion `r03_window_scan.py` used to rank windows, so the numbers are comparable; it is deliberately not visibility-based, because a floor-length gown keeps ankles at visibility ~0.2 even when the whole body is framed (the strict ankle-visibility variant would give 0.097 on the same window). `usable` = body in frame AND not interpolated by the cleaner. The clip-vs-guide row is the **ceiling**: a generator conditioned on the same guide cannot beat the guide's own agreement with the clip.


## Verdicts

| window | gen vs guide | gen vs clip (all frames) | gen vs clip (usable frames) | gen/clip-floor ratio | vs ceiling | rhythm | audio same track | costume lock |
|---|---|---|---|---|---|---|---|---|
| w501 | PASS | FAIL | PASS | 0.896 | PASS | FAIL | PASS | PASS |
| w502 | FAIL | FAIL | FAIL | 0.78 | PASS | FAIL | PASS | PASS |
| w503 | PASS | FAIL | FAIL | 0.925 | PASS | FAIL | PASS | PASS |

Thresholds: gen-vs-guide median <= 0.25 torso units; gen-vs-clip rigid median <= 0.4; both <= null p5 with null z >= 2.0; rhythm |lag| <= 2.0 frames and r >= 0.5; audio envelope r >= 0.99.

`gen/clip-floor ratio` = gen-vs-clip rigid median (usable frames) / clip-vs-guide rigid median (all frames); `vs ceiling` PASSes at ratio <= 1.2. This is the gate to read on this footage: the ground-truth clip is a cinematic MV (close-ups, whip pans, cuts) while the guide is a fixed-camera mannequin, so clip-vs-guide already carries 0.20-0.58 torso units of camera/composition difference that no render can remove. The absolute gen-vs-clip threshold stays in the table as a diagnostic.


## 1) Pose fidelity per window

`joint_err` = mean 2D joint distance in torso-length units (hip-centred, torso-scaled) over the 9 upper-body joints. `rigid` = same after rotating the target pose onto the reference with the best 2D rotation, which removes a camera-azimuth/roll difference; `framing` = sqrt(raw^2 - rigid^2) is the part of the raw error explained by composition rather than by the body pose. Null = reference stream's frames shuffled in 8-frame blocks (30x).

| window | pair | handedness | median (torso u) | p95 | rigid median | framing | angle med (deg) | null med | null p5 | z | p_perm | null z (rigid) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| w501 | gen vs guide | raw | 0.2039 | 1.0856 | 0.191 | 0.0716 | 19.5702 | 0.4225 | 0.347 | 3.0 | 0.0323 | 4.16 |
| w501 | gen vs clip | raw | 0.3564 | 1.6602 | 0.3366 | 0.1172 | 42.8356 | 0.3875 | 0.3544 | 1.47 | 0.0968 | 0.86 |
| w501 | clip vs guide (ceiling) | raw | 0.4394 | 1.2776 | 0.3777 | 0.2245 | 40.486 | 0.5257 | 0.4629 | 1.97 | 0.0323 | 1.59 |
| w502 | gen vs guide | swapped | 0.1772 | 0.2579 | 0.1705 | 0.0484 | 22.1628 | 0.2281 | 0.1964 | 1.88 | 0.0645 | 2.2 |
| w502 | gen vs clip | raw | 1.1095 | 1.7237 | 0.407 | 1.0321 | 75.9144 | 1.1367 | 0.9802 | 0.37 | 0.3871 | 1.13 |
| w502 | clip vs guide (ceiling) | swapped | 0.8146 | 1.7679 | 0.4779 | 0.6597 | 71.3573 | 1.1028 | 0.8873 | 2.7 | 0.0323 | 0.38 |
| w503 | gen vs guide | swapped | 0.1695 | 0.4962 | 0.1584 | 0.0605 | 15.4686 | 0.2343 | 0.1956 | 2.75 | 0.0323 | 2.44 |
| w503 | gen vs clip | raw | 1.0313 | 4.0592 | 0.4126 | 0.9451 | 59.6585 | 0.9638 | 0.4404 | -0.29 | 0.7097 | -0.72 |
| w503 | clip vs guide (ceiling) | swapped | 0.7502 | 3.9482 | 0.432 | 0.6133 | 63.0763 | 0.9652 | 0.6381 | 1.45 | 0.0968 | -0.73 |

**Floor check (rigid).** gen→clip vs clip→guide, per window:

| window | gen→clip rigid | clip→guide rigid (floor) | gen/clip ratio | n (gen→clip) |
|---|---|---|---|---|
| w501 | 0.3384 | 0.384 | 0.881 | 24 |
| w502 | 0.3727 | 0.4679 | 0.797 | 14 |
| w503 | 0.3994 | 0.4233 | 0.944 | 17 |

A ratio at or below 1.0 means the rendered clip is as close to the original dance as the guide itself is; the residual is then dominated by the upstream retarget, not by the generator.


## Costume lock — midriff band

Why not reuse the colour histogram: the locked gown and the two-piece outfit share the same red+gold palette, so `hist cosine` stays high even when the garment structure changes. The structural difference shows up at the waist, so measure that band directly (torso box middle 40 % width, 45-70 % height; red fabric = hue within +-25 deg of red with sat >= 0.70, bare skin = hue 5-45 deg with sat 0.20-0.60).

| window | waist red median | min red | skin median | skin p75 | valid frames | invalid frames | tier | verdict |
|---|---|---|---|---|---|---|---|---|
| w501 | 0.595 | 0.547 | 0.291 | 0.3 | 5/6 | f98 (single-frame occlusion (arm/veil across the midriff band)) | soft (machine boundary; human visual PASS required) | PASS |
| w502 | 0.612 | 0.603 | 0.283 | 0.285 | 6/6 | none | soft (machine boundary; human visual PASS required) | PASS |
| w503 | 0.584 | 0.572 | 0.303 | 0.318 | 5/6 | f98 (band-on-background (red+skin<0.50)) | soft (machine boundary; human visual PASS required) | PASS |

Criterion (two tier, valid frames only). Strict: waist red >= 0.6 and skin <= 0.25. Soft: red >= 0.45 and the *minimum* per-frame red >= 0.4 and skin p75 <= 0.35. The soft tier exists because a strapless / bandeau gown legitimately exposes the chest and the strip above the gold belt, so the red share cannot reach the strict level even when the dress is locked. A soft-tier PASS is a machine boundary case and must be confirmed by eye on the identity sheet; a bare-midriff two-piece outfit still fails both tiers (w302 v1: red 0.500 / skin 0.352, min red 0.111). **Measurement validity guard**: a sampled frame is excluded (and listed above) when red+skin < 0.50 (the band landed on background/shadow, typically with both arms raised — w503 f98 measured red = skin = 0.000) or when the pose band collapses below 3 % of the image. Without this guard those frames were reported as `breach` even though the gown was intact, so the verdict counts only valid frames and reports how many survived. Confirm visually on `r04_wC_identity_sheet.png`. Detailed write-up: `r04_costume_report.md`.


## 2) Rhythm — motion-energy envelope, gen vs clip

| window | lag (frames) | lag (ms) | r @best | r @0 | null median | null z |
|---|---|---|---|---|---|---|
| w501 | -0.041 | -1.7 | 0.2023 | 0.2023 | -0.0299 | 1.7 |
| w502 | -12.0 | -500.0 | 0.0563 | -0.2279 | 0.0186 | -2.11 |
| w503 | 0.325 | 13.6 | 0.0306 | 0.0306 | -0.048 | 1.07 |

### Timing chain — is the lag added by the render or already upstream?

Cross-correlation of the same pose-energy curves (max |lag| 15 frames). If `guide vs clip` is already offset, the render is not the one introducing it.

| window | gen vs guide | guide vs clip | gen vs clip |
|---|---|---|---|
| w501 | r 0.627 @ +4f | r 0.525 @ -4f | r 0.202 @ +0f |
| w502 | r 0.518 @ -6f | r 0.447 @ -1f | r 0.204 @ -15f |
| w503 | r 0.572 @ +13f | r 0.298 @ -14f | r 0.031 @ +0f |

## 3) Audio — is the render using the clip's track?

| window | gen duration | clip duration | RMS envelope r @0 | r @best | lag (frames) | same track |
|---|---|---|---|---|---|---|
| w501 | 5.184 s | 5.155 s | 0.9999 | 0.9999 | 0 | True |
| w502 | 5.184 s | 5.155 s | 0.9999 | 0.9999 | 0 | True |
| w503 | 5.184 s | 5.155 s | 0.9999 | 0.9999 | 0 | True |

## 4) Cross-window identity / costume consistency

Descriptors are taken from 6 centred upper-body crops per render: HSV histogram cosine (pose-bbox crop), face-region HSV histogram cosine, and the area fraction of the dominant saturated garment hue. These are colour/appearance descriptors, not a face-embedding model — reported as such.

| pair | kind | person hist cosine | face hist cosine | garment hue | hue_circ_deg | garment area |
|---|---|---|---|---|---|---|
| w501 vs w502 | gen vs gen (cross-window) | 0.9534 | 0.9635 | 3/3 | 0 | 0.3057/0.3144 |
| w501 vs w503 | gen vs gen (cross-window) | 0.9675 | 0.9676 | 3/4 | 2 | 0.3057/0.3082 |
| w502 vs w503 | gen vs gen (cross-window) | 0.9617 | 0.9679 | 3/4 | 2 | 0.3144/0.3082 |
| w501 vs w501 | gen vs clip (same window) | 0.2951 | 0.4885 | 3/6 | 6 | 0.3057/0.1711 |
| w502 vs w502 | gen vs clip (same window) | 0.1282 | 0.3861 | 3/11 | 16 | 0.3144/0.0923 |
| w503 vs w503 | gen vs clip (same window) | 0.2137 | 0.4641 | 4/5 | 2 | 0.3082/0.1439 |

Mean person-histogram cosine 0.5866, cross-window 0.9609 (hist threshold 0.9), cross-window face 0.9663 (threshold 0.9), same-window gen-vs-clip 0.2123, mean face cosine 0.7063.

`hue_circ_deg` is the circular hue distance in degrees: OpenCV hue wraps at 180, so hue 8 and hue 179 are the SAME red and a linear histogram cosine under-rates them.


### Manual score sheet (human 1-10, >=7 required)

Open `r04_wC_identity_sheet.png`: 6 centred crops per window, labelled `window fNNN`. Score each frame on (i) same face, (ii) same red-gold floor-length gown with phoenix embroidery, (iii) same gold phoenix crown / hair, (iv) no costume drift to a two-piece or a different colour.

| window | f0 | f24 | f48 | f73 | f98 | f123 | mean (1-10) |
|---|---|---|---|---|---|---|---|
| w501 |  |  |  |  |  |  |  |
| w502 |  |  |  |  |  |  |  |
| w503 |  |  |  |  |  |  |  |

(blank cells are filled in by the reviewer; the objective proxies are the cosines above and the frame-to-frame stability below)

| window | frame-to-frame person-hist cosine (within one render) |
|---|---|
| w501 | 0.7943 |
| w502 | 0.8219 |
| w503 | 0.7663 |

`gen vs clip (same window)` is a *different-conditioning* control: the original footage is a different performer/costume pipeline, so a low person-hist cosine there means the descriptor is sensitive, not that identity failed. The acceptance signal is `gen vs gen (cross-window)`.


## 5) Comparison montage

`r04_wC_montage_compare.png` — per window three rows: clip.mp4 (ground truth) / guide / generated, 6 frames each, same frame indices.

## Files

- `r04_wC_metrics.json` — every number, per-frame series, per-window data
- `r04_wC_report.md` — this file
- `r04_wC_montage_compare.png` — clip / guide / gen, 6 frames per row
- `r04_wC_identity_sheet.png` — 6 centred frames per window for the 1-10 score
- `r04_wC_per_frame.csv` — per-window per-frame errors and energies

## How to reproduce

```powershell
cd D:\AI-Design\tela-native\rd
D:\AI-Design\mocap\env\Scripts\python.exe r13\qc\r04_w04_qc.py --mode windows
# self-test on the existing shot07 trio:
D:\AI-Design\mocap\env\Scripts\python.exe r13\qc\r04_w04_qc.py --mode selftest
```

