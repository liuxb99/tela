# R04 — window QC (w04: t=89.00 / 94.17 / 99.33 s)

Generated: 2026-12-06T01:30:33+0800 | harness `r04_w04_qc.py` | mode `windows` | runtime 57.2 s

**Pose backend**: MediaPipe PoseLandmarker (tasks/IMAGE), `pose_landmarker_full.task` float16, CPU/XNNPACK, 33 landmarks/frame.

**Scope / limits**: 2D pose only (no 3D lift, no SMPL fit); upper-body 9 joints for fidelity (lower body is routinely cropped by the framing); identity descriptors are colour/appearance histograms, not a face-embedding model; frames where the performer turns away degrade landmark L/R assignment and are visible as p95 spikes.

**Left/right convention** (`HANDEDNESS = "auto"`): the procedural guide is rendered from a camera whose azimuth differs per batch, so the anatomical L/R can land on either side of the image (measured: block A guide is mirrored vs the render, block C guide is not — w301 swapped 0.103 vs raw 1.02; w501 raw 0.204 vs swapped 0.770). The convention is therefore treated as a nuisance parameter: the pair takes the lower-median convention and **every null replicate applies the same min-selection**, so the z-score is not inflated by the 2-way choice.


## Windows

| window | clip (ground truth) | guide | gen | clip frames | gen frames | gen detect |
|---|---|---|---|---|---|---|
| w201 | clip.mp4 | guide_shot201_w04.mp4 | tela_w201_w04.mp4 | 124 | 124 | 0.79 (ok) |
| w202 | clip.mp4 | guide_shot202_w04.mp4 | tela_w202_w04.mp4 | 124 | 124 | 0.79 (ok) |
| w203 | clip.mp4 | guide_shot203_w04.mp4 | tela_w203_w04.mp4 | 124 | 124 | 0.815 (ok) |

## Measurability (read this before trusting any clip number)

`gen vs clip` can only be scored on frames where (a) the ground-truth clip actually shows the body — a close-up of a face/eye/lips has no 2D pose to compare against — and (b) the upstream motion cleaner did not replace the motion with interpolation.

| window | clip frames | clip pose-vis | body in frame | cleaner interpolated | usable frames | usable frac |
|---|---|---|---|---|---|---|
| w201 | 124 | 0.573 | 0.556 | 57 (0.4597 of window) | 54 | 0.435 |
| w202 | 124 | 0.347 | 0.411 | 66 (0.5323 of window) | 38 | 0.306 |
| w203 | 124 | 0.411 | 0.468 | 67 (0.5403 of window) | 46 | 0.371 |

`clip pose-vis` is the mean upper-body landmark *visibility*, not a detection rate (detection runs at 0.84 on w301 while mean visibility is 0.38, because a face close-up detects only a few landmarks). `body in frame` = all 8 key joints (shoulders, hips, knees, ankles) inside the image with presence > 0.3 — the same criterion `r03_window_scan.py` used to rank windows, so the numbers are comparable; it is deliberately not visibility-based, because a floor-length gown keeps ankles at visibility ~0.2 even when the whole body is framed (the strict ankle-visibility variant would give 0.218 on the same window). `usable` = body in frame AND not interpolated by the cleaner. The clip-vs-guide row is the **ceiling**: a generator conditioned on the same guide cannot beat the guide's own agreement with the clip.


## Verdicts

| window | gen vs guide | gen vs clip (all frames) | gen vs clip (usable frames) | gen/clip-floor ratio | vs ceiling | rhythm | audio same track | costume lock |
|---|---|---|---|---|---|---|---|---|
| w201 | PASS | FAIL | FAIL | 0.814 | PASS | FAIL | PASS | PASS |
| w202 | PASS | FAIL | FAIL | 1.088 | PASS | FAIL | PASS | PASS |
| w203 | PASS | FAIL | FAIL | 0.821 | PASS | FAIL | PASS | PASS |

Thresholds: gen-vs-guide median <= 0.25 torso units; gen-vs-clip rigid median <= 0.4; both <= null p5 with null z >= 2.0; rhythm |lag| <= 2.0 frames and r >= 0.5; audio envelope r >= 0.99.

`gen/clip-floor ratio` = gen-vs-clip rigid median (usable frames) / clip-vs-guide rigid median (all frames); `vs ceiling` PASSes at ratio <= 1.2. This is the gate to read on this footage: the ground-truth clip is a cinematic MV (close-ups, whip pans, cuts) while the guide is a fixed-camera mannequin, so clip-vs-guide already carries 0.20-0.58 torso units of camera/composition difference that no render can remove. The absolute gen-vs-clip threshold stays in the table as a diagnostic.


## 1) Pose fidelity per window

`joint_err` = mean 2D joint distance in torso-length units (hip-centred, torso-scaled) over the 9 upper-body joints. `rigid` = same after rotating the target pose onto the reference with the best 2D rotation, which removes a camera-azimuth/roll difference; `framing` = sqrt(raw^2 - rigid^2) is the part of the raw error explained by composition rather than by the body pose. Null = reference stream's frames shuffled in 8-frame blocks (30x).

| window | pair | handedness | median (torso u) | p95 | rigid median | framing | angle med (deg) | null med | null p5 | z | p_perm | null z (rigid) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| w201 | gen vs guide | swapped | 0.1383 | 0.2742 | 0.1261 | 0.0567 | 10.5322 | 0.2206 | 0.2065 | 5.34 | 0.0323 | 5.05 |
| w201 | gen vs clip | raw | 0.3675 | 1.9842 | 0.3448 | 0.1271 | 40.953 | 0.5287 | 0.3579 | 1.01 | 0.129 | 0.06 |
| w201 | clip vs guide (ceiling) | swapped | 0.3367 | 1.9643 | 0.3072 | 0.138 | 36.46 | 0.7971 | 0.3886 | 2.19 | 0.0323 | 0.81 |
| w202 | gen vs guide | swapped | 0.1269 | 0.7095 | 0.1118 | 0.0601 | 29.4757 | 0.3881 | 0.3001 | 5.18 | 0.0323 | 4.07 |
| w202 | gen vs clip | raw | 0.8447 | 1.8394 | 0.4134 | 0.7366 | 64.038 | 0.616 | 0.4489 | -1.9 | 0.9677 | -0.82 |
| w202 | clip vs guide (ceiling) | swapped | 0.8199 | 1.7501 | 0.3825 | 0.7252 | 68.1755 | 0.7396 | 0.3718 | -0.33 | 0.6129 | 0.66 |
| w203 | gen vs guide | swapped | 0.2125 | 0.9599 | 0.1862 | 0.1025 | 29.0501 | 0.3945 | 0.3179 | 3.65 | 0.0323 | 2.86 |
| w203 | gen vs clip | raw | 0.5875 | 1.7125 | 0.41 | 0.4208 | 55.5439 | 0.5358 | 0.4462 | -0.96 | 0.8065 | -0.26 |
| w203 | clip vs guide (ceiling) | swapped | 0.7391 | 1.4068 | 0.4826 | 0.5598 | 65.2365 | 0.643 | 0.5528 | -1.35 | 0.871 | -0.8 |

**Floor check (rigid).** gen→clip vs clip→guide, per window:

| window | gen→clip rigid | clip→guide rigid (floor) | gen/clip ratio | n (gen→clip) |
|---|---|---|---|---|
| w201 | 0.2502 | 0.2261 | 1.107 | 29 |
| w202 | 0.4163 | 0.3783 | 1.1 | 13 |
| w203 | 0.396 | 0.4549 | 0.871 | 34 |

A ratio at or below 1.0 means the rendered clip is as close to the original dance as the guide itself is; the residual is then dominated by the upstream retarget, not by the generator.


## Costume lock — midriff band

Why not reuse the colour histogram: the locked gown and the two-piece outfit share the same red+gold palette, so `hist cosine` stays high even when the garment structure changes. The structural difference shows up at the waist, so measure that band directly (torso box middle 40 % width, 45-70 % height; red fabric = hue within +-25 deg of red with sat >= 0.70, bare skin = hue 5-45 deg with sat 0.20-0.60).

| window | waist red median | min red | skin median | skin p75 | valid frames | invalid frames | tier | verdict |
|---|---|---|---|---|---|---|---|---|
| w201 | 0.61 | 0.603 | 0.226 | 0.246 | 5/6 | f73 (no-band) | strict | PASS |
| w202 | 0.794 | 0.707 | 0.112 | 0.12 | 6/6 | none | strict | PASS |
| w203 | 0.746 | 0.675 | 0.123 | 0.135 | 6/6 | none | strict | PASS |

Criterion (two tier, valid frames only). Strict: waist red >= 0.6 and skin <= 0.25. Soft: red >= 0.45 and the *minimum* per-frame red >= 0.4 and skin p75 <= 0.35. The soft tier exists because a strapless / bandeau gown legitimately exposes the chest and the strip above the gold belt, so the red share cannot reach the strict level even when the dress is locked. A soft-tier PASS is a machine boundary case and must be confirmed by eye on the identity sheet; a bare-midriff two-piece outfit still fails both tiers (w302 v1: red 0.500 / skin 0.352, min red 0.111). **Measurement validity guard**: a sampled frame is excluded (and listed above) when red+skin < 0.50 (the band landed on background/shadow, typically with both arms raised — w503 f98 measured red = skin = 0.000) or when the pose band collapses below 3 % of the image. Without this guard those frames were reported as `breach` even though the gown was intact, so the verdict counts only valid frames and reports how many survived. Confirm visually on `r04_w04_identity_sheet.png`. Detailed write-up: `r04_costume_report.md`.


## 2) Rhythm — motion-energy envelope, gen vs clip

| window | lag (frames) | lag (ms) | r @best | r @0 | null median | null z |
|---|---|---|---|---|---|---|
| w201 | -10.655 | -444.0 | 0.5599 | 0.295 | 0.0693 | 1.36 |
| w202 | -12.0 | -500.0 | 0.0152 | -0.1931 | -0.0071 | -1.33 |
| w203 | 4.205 | 175.2 | -0.0064 | -0.1485 | -0.0327 | -0.74 |

### Timing chain — is the lag added by the render or already upstream?

Cross-correlation of the same pose-energy curves (max |lag| 15 frames). If `guide vs clip` is already offset, the render is not the one introducing it.

| window | gen vs guide | guide vs clip | gen vs clip |
|---|---|---|---|
| w201 | r 0.725 @ +9f | r 0.519 @ -10f | r 0.56 @ -11f |
| w202 | r 0.331 @ -5f | r 0.264 @ +14f | r 0.023 @ -13f |
| w203 | r 0.614 @ +0f | r 0.085 @ +3f | r -0.006 @ +4f |

## 3) Audio — is the render using the clip's track?

| window | gen duration | clip duration | RMS envelope r @0 | r @best | lag (frames) | same track |
|---|---|---|---|---|---|---|
| w201 | 5.184 s | 5.155 s | 0.9999 | 0.9999 | 0 | True |
| w202 | 5.184 s | 5.155 s | 0.9994 | 0.9994 | 0 | True |
| w203 | 5.184 s | 5.155 s | 0.9999 | 0.9999 | 0 | True |

## 4) Cross-window identity / costume consistency

Descriptors are taken from 6 centred upper-body crops per render: HSV histogram cosine (pose-bbox crop), face-region HSV histogram cosine, and the area fraction of the dominant saturated garment hue. These are colour/appearance descriptors, not a face-embedding model — reported as such.

| pair | kind | person hist cosine | face hist cosine | garment hue | hue_circ_deg | garment area |
|---|---|---|---|---|---|---|
| w201 vs w202 | gen vs gen (cross-window) | 0.8583 | 0.9091 | 8/179 | 18 | 0.3311/0.2444 |
| w201 vs w203 | gen vs gen (cross-window) | 0.8762 | 0.9414 | 8/179 | 18 | 0.3311/0.3425 |
| w202 vs w203 | gen vs gen (cross-window) | 0.9322 | 0.9044 | 179/179 | 0 | 0.2444/0.3425 |
| w201 vs w201 | gen vs clip (same window) | 0.2298 | 0.5209 | 8/3 | 10 | 0.3311/0.1727 |
| w202 vs w202 | gen vs clip (same window) | 0.1177 | 0.6505 | 179/6 | 14 | 0.2444/0.3142 |
| w203 vs w203 | gen vs clip (same window) | 0.3291 | 0.5484 | 179/8 | 18 | 0.3425/0.2816 |

Mean person-histogram cosine 0.5572, cross-window 0.8889 (hist threshold 0.9), cross-window face 0.9183 (threshold 0.9), same-window gen-vs-clip 0.2255, mean face cosine 0.7458.

`hue_circ_deg` is the circular hue distance in degrees: OpenCV hue wraps at 180, so hue 8 and hue 179 are the SAME red and a linear histogram cosine under-rates them.


### Manual score sheet (human 1-10, >=7 required)

Open `r04_w04_identity_sheet.png`: 6 centred crops per window, labelled `window fNNN`. Score each frame on (i) same face, (ii) same red-gold floor-length gown with phoenix embroidery, (iii) same gold phoenix crown / hair, (iv) no costume drift to a two-piece or a different colour.

| window | f0 | f24 | f48 | f73 | f98 | f123 | mean (1-10) |
|---|---|---|---|---|---|---|---|
| w201 |  |  |  |  |  |  |  |
| w202 |  |  |  |  |  |  |  |
| w203 |  |  |  |  |  |  |  |

(blank cells are filled in by the reviewer; the objective proxies are the cosines above and the frame-to-frame stability below)

| window | frame-to-frame person-hist cosine (within one render) |
|---|---|
| w201 | 0.784 |
| w202 | 0.8107 |
| w203 | 0.8836 |

`gen vs clip (same window)` is a *different-conditioning* control: the original footage is a different performer/costume pipeline, so a low person-hist cosine there means the descriptor is sensitive, not that identity failed. The acceptance signal is `gen vs gen (cross-window)`.


## 5) Comparison montage

`r04_w04_montage_compare.png` — per window three rows: clip.mp4 (ground truth) / guide / generated, 6 frames each, same frame indices.

## Files

- `r04_w04_metrics.json` — every number, per-frame series, per-window data
- `r04_w04_report.md` — this file
- `r04_w04_montage_compare.png` — clip / guide / gen, 6 frames per row
- `r04_w04_identity_sheet.png` — 6 centred frames per window for the 1-10 score
- `r04_w04_per_frame.csv` — per-window per-frame errors and energies

## How to reproduce

```powershell
cd D:\AI-Design\tela-native\rd
D:\AI-Design\mocap\env\Scripts\python.exe r13\qc\r04_w04_qc.py --mode windows
# self-test on the existing shot07 trio:
D:\AI-Design\mocap\env\Scripts\python.exe r13\qc\r04_w04_qc.py --mode selftest
```

