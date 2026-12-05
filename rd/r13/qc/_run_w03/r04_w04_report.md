# R04 — window QC (w04: t=89.00 / 94.17 / 99.33 s)

Generated: 2026-12-05T23:39:41+0800 | harness `r04_w04_qc.py` | mode `windows` | runtime 17.9 s

**Pose backend**: MediaPipe PoseLandmarker (tasks/IMAGE), `pose_landmarker_full.task` float16, CPU/XNNPACK, 33 landmarks/frame.

**Scope / limits**: 2D pose only (no 3D lift, no SMPL fit); upper-body 9 joints for fidelity (lower body is routinely cropped by the framing); identity descriptors are colour/appearance histograms, not a face-embedding model; frames where the performer turns away degrade landmark L/R assignment and are visible as p95 spikes.

**Frozen report constants** (never re-selected per clip): `GUIDE_HANDEDNESS_FROZEN = "swapped"` for anything compared against the procedural guide; `CLIP_HANDEDNESS_FROZEN = "raw"` for anything compared against real footage.


## Windows

| window | clip (ground truth) | guide | gen | clip frames | gen frames | gen detect |
|---|---|---|---|---|---|---|
| w101 | clip.mp4 | guide_shot101_w03.mp4 | tela_w101_w03.mp4 | 124 | 124 | 1.0 (ok) |

## Measurability (read this before trusting any clip number)

`gen vs clip` can only be scored on frames where (a) the ground-truth clip actually shows the body — a close-up of a face/eye/lips has no 2D pose to compare against — and (b) the upstream motion cleaner did not replace the motion with interpolation.

| window | clip frames | clip pose det | body in frame | cleaner interpolated | usable frames | usable frac |
|---|---|---|---|---|---|---|
| w101 | 124 | 0.347 | 0.081 | 76 (0.6129 of window) | 10 | 0.081 |

`body in frame` = both knees and both ankles inside the image; `usable` = body in frame AND not interpolated by the cleaner. The clip-vs-guide row is the **ceiling**: a generator conditioned on the same guide cannot beat the guide's own agreement with the clip.


## Verdicts

| window | gen vs guide | gen vs clip (all frames) | gen vs clip (usable frames) | clip vs guide floor | rhythm | audio same track |
|---|---|---|---|---|---|---|
| w101 | FAIL | FAIL | INCONCLUSIVE | 1.7702 | UNMEASURABLE | PASS |

Thresholds: gen-vs-guide median <= 0.25 torso units; gen-vs-clip rigid median <= 0.4; both <= null p5 with null z >= 2.0; rhythm |lag| <= 2.0 frames and r >= 0.5; audio envelope r >= 0.99.


## 1) Pose fidelity per window

`joint_err` = mean 2D joint distance in torso-length units (hip-centred, torso-scaled) over the 9 upper-body joints. `rigid` = same after rotating the target pose onto the reference with the best 2D rotation, which removes a camera-azimuth/roll difference; `framing` = sqrt(raw^2 - rigid^2) is the part of the raw error explained by composition rather than by the body pose. Null = reference stream's frames shuffled in 8-frame blocks (30x).

| window | pair | handedness | median (torso u) | p95 | rigid median | framing | angle med (deg) | null med | null p5 | z | p_perm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| w101 | gen vs guide | swapped | 0.2629 | 1.4653 | 0.2817 | 0.0 | 13.8888 | 0.2522 | 0.2225 | -0.44 | 0.5806 |
| w101 | gen vs clip | raw | 1.3392 | 1.8439 | 0.4994 | 1.2426 | 66.0783 | 1.3438 | 1.2982 | 0.2 | 0.4516 |
| w101 | clip vs guide (ceiling) | swapped | 1.7702 | 1.8148 | 0.4161 | 1.7206 | 71.8806 | 1.6074 | 0.8015 | -0.5 | 0.9333 |

## 2) Rhythm — motion-energy envelope, gen vs clip

| window | lag (frames) | lag (ms) | r @best | r @0 | null median | null z |
|---|---|---|---|---|---|---|
| w101 | unmeasurable | - | - | - | - | - |

## 3) Audio — is the render using the clip's track?

| window | gen duration | clip duration | RMS envelope r @0 | r @best | lag (frames) | same track |
|---|---|---|---|---|---|---|
| w101 | 5.184 s | 5.155 s | 1.0 | 1.0 | 0 | True |

## 4) Cross-window identity / costume consistency

Descriptors are taken from 6 centred upper-body crops per render: HSV histogram cosine (pose-bbox crop), face-region HSV histogram cosine, and the area fraction of the dominant saturated garment hue. These are colour/appearance descriptors, not a face-embedding model — reported as such.

| pair | kind | person hist cosine | face hist cosine | garment hue | garment area |
|---|---|---|---|---|---|
| w101 vs w101 | gen vs clip (same window) | 0.0944 | 0.5739 | 179/3 | 0.3987/0.0586 |

Mean person-histogram cosine 0.0944, cross-window None (threshold 0.9), same-window gen-vs-clip 0.0944, mean face cosine 0.5739.

Manual score sheet: `r04_w04_identity_sheet.png` — 6 centred frames per window with frame numbers, for the human 1-10 identity score (>=7 required).

| window | frame-to-frame person-hist cosine (within one render) |
|---|---|
| w101 | 0.9301 |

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

