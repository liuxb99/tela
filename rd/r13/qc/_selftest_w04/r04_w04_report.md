# R04 — window-QC harness self-test (shot07 trio)

This run exercises the *same* code path on a trio whose history is already known (`r14/tela_shot07_r02.mp4` + `r14/guide_shot07_v1.mp4` + `r11/shots/07_*/source.mp4`), so the numbers can be checked against the validated shot07 report before the real w04 windows exist. **`gen vs clip` here is a negative control**, not the acceptance metric: that render was conditioned on `guide_shot07` (a re-posed retarget), not on the r11 source.

Generated: 2026-12-05T23:33:41+0800 | harness `r04_w04_qc.py` | mode `selftest` | runtime 16.8 s

**Pose backend**: MediaPipe PoseLandmarker (tasks/IMAGE), `pose_landmarker_full.task` float16, CPU/XNNPACK, 33 landmarks/frame.

**Scope / limits**: 2D pose only (no 3D lift, no SMPL fit); upper-body 9 joints for fidelity (lower body is routinely cropped by the framing); identity descriptors are colour/appearance histograms, not a face-embedding model; frames where the performer turns away degrade landmark L/R assignment and are visible as p95 spikes.

**Frozen report constants** (never re-selected per clip): `GUIDE_HANDEDNESS_FROZEN = "swapped"` for anything compared against the procedural guide; `CLIP_HANDEDNESS_FROZEN = "raw"` for anything compared against real footage.


## Windows

| window | clip (ground truth) | guide | gen | clip frames | gen frames | gen detect |
|---|---|---|---|---|---|---|
| selftest_shot07 | source.mp4 | guide_shot07_v1.mp4 | tela_shot07_r02.mp4 | 124 | 124 | 0.734 (ok) |

## Measurability (read this before trusting any clip number)

`gen vs clip` can only be scored on frames where (a) the ground-truth clip actually shows the body — a close-up of a face/eye/lips has no 2D pose to compare against — and (b) the upstream motion cleaner did not replace the motion with interpolation.

| window | clip frames | clip pose det | body in frame | cleaner interpolated | usable frames | usable frac |
|---|---|---|---|---|---|---|
| selftest_shot07 | 124 | 0.621 | 0.065 | 0 (- of window) | 8 | 0.065 |

`body in frame` = both knees and both ankles inside the image; `usable` = body in frame AND not interpolated by the cleaner. The clip-vs-guide row is the **ceiling**: a generator conditioned on the same guide cannot beat the guide's own agreement with the clip.


## Verdicts

| window | gen vs guide | gen vs clip (all frames) | gen vs clip (usable frames) | clip vs guide floor | rhythm | audio same track |
|---|---|---|---|---|---|---|
| selftest_shot07 | PASS | FAIL | INCONCLUSIVE | 0.3843 | PASS | PASS |

Thresholds: gen-vs-guide median <= 0.25 torso units; gen-vs-clip rigid median <= 0.4; both <= null p5 with null z >= 2.0; rhythm |lag| <= 2.0 frames and r >= 0.5; audio envelope r >= 0.99.


## 1) Pose fidelity per window

`joint_err` = mean 2D joint distance in torso-length units (hip-centred, torso-scaled) over the 9 upper-body joints. `rigid` = same after rotating the target pose onto the reference with the best 2D rotation, which removes a camera-azimuth/roll difference; `framing` = sqrt(raw^2 - rigid^2) is the part of the raw error explained by composition rather than by the body pose. Null = reference stream's frames shuffled in 8-frame blocks (30x).

| window | pair | handedness | median (torso u) | p95 | rigid median | framing | angle med (deg) | null med | null p5 | z | p_perm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| selftest_shot07 | gen vs guide | swapped | 0.1031 | 0.8719 | 0.0971 | 0.0346 | 9.0268 | 0.2585 | 0.19 | 2.97 | 0.0323 |
| selftest_shot07 | gen vs clip | raw | 0.3125 | 0.4598 | 0.314 | 0.0 | 33.5582 | 0.284 | 0.2262 | -0.69 | 0.7097 |
| selftest_shot07 | clip vs guide (ceiling) | swapped | 0.3843 | 1.0167 | 0.3594 | 0.1362 | 34.8312 | 0.3399 | 0.2833 | -1.0 | 0.7742 |

## 2) Rhythm — motion-energy envelope, gen vs clip

| window | lag (frames) | lag (ms) | r @best | r @0 | null median | null z |
|---|---|---|---|---|---|---|
| selftest_shot07 | 0.037 | 1.5 | 0.8945 | 0.8945 | -0.0657 | 3.98 |

## 3) Audio — is the render using the clip's track?

| window | gen duration | clip duration | RMS envelope r @0 | r @best | lag (frames) | same track |
|---|---|---|---|---|---|---|
| selftest_shot07 | 5.184 s | 5.184 s | 1.0 | 1.0 | 0 | True |

## 4) Cross-window identity / costume consistency

Descriptors are taken from 6 centred upper-body crops per render: HSV histogram cosine (pose-bbox crop), face-region HSV histogram cosine, and the area fraction of the dominant saturated garment hue. These are colour/appearance descriptors, not a face-embedding model — reported as such.

| pair | kind | person hist cosine | face hist cosine | garment hue | garment area |
|---|---|---|---|---|---|
| selftest_shot07 vs selftest_shot07 | gen vs clip (same window) | 0.1841 | 0.8341 | 0/8 | 0.3326/0.1641 |

Mean person-histogram cosine 0.1841, cross-window None (threshold 0.9), same-window gen-vs-clip 0.1841, mean face cosine 0.8341.

Manual score sheet: `r04_w04_identity_sheet.png` — 6 centred frames per window with frame numbers, for the human 1-10 identity score (>=7 required).

| window | frame-to-frame person-hist cosine (within one render) |
|---|---|
| selftest_shot07 | 0.8336 |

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

