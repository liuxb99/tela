# R15 / R03 — camera-compensated dance-sync QC

Nine generated windows (`rd/r14/windows/{wA,wB,wC}/*`), compared against the original footage window (`clip.mp4`) and the motion condition (`guide_*.mp4`, not used as a reference here). Pose backend: **MediaPipe PoseLandmarker (full, CPU)**; camera motion: **Farneback flow + RANSAC similarity on masked background**, validated by background MAD before/after warp, **not accumulated across scene cuts**.

## Answers to the two mandated questions

**(i) Does camera compensation raise the motion correlation?** screen-space pose-error median 0.567 -> camera-compensated 0.524 torso units (mean per window); motion-energy r: screen 0.306 -> camera-compensated 0.305. Camera compensation gives only a **small** improvement (pose delta -0.042 torso units, motion-energy delta -0.000): the handheld-vs-fixed-camera mismatch accounts for a minor part of the gap, not the main part.

Camera-estimate availability (bounds how much (i) can be tested): the background flow model was solved on a median **0.130** of clip frames and **failed on 0.398** median; windows/segments where it failed fall back to the per-frame Kabsch (`rigid`) metric instead of the stabilised one. The camera hypothesis can therefore only be refuted for the compensated 60%, not for every frame.

**(ii) Best single metric for "dances like the original"**: **camera-compensated motion energy** — median |null z| across the nine windows: camera-compensated pose agreement 0.568, rigid 0.818, joint-angle trajectory 0.702, root-motion DTW 0.285, beat onset match 0.863, camera-compensated motion energy 2.348; *camera-compensated motion energy* is the only metric that clears z>=2, because it compares the two bodies frame by frame instead of relying on audio periodicity (may not exist), root travel (lost upstream by construction) or footwork (hidden by the gown). Suggested gate: `camera-compensated motion energy null z >= 2 AND r >= 0.35 (8-frame block shuffle, 30 reps), reported together with the clip-vs-guide floor, root travel ratio and costume tier as diagnostics — and never alone: energy agreement is necessary, not sufficient, for 'dances like the original'`.

## Per-window table

| window | pose med (z) | pose raw | pose rigid | angle MAE (circ r) | root path gen/clip (ratio) | DTW norm | feet cov / steps / timing | beat hit (z, cv) | energy r screen/stab/body | clip cam path | gen cam path | verdicts |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wA/w301 | 0.429 (-0.165) | 0.494 | 0.397 | 38.390 (0.654) | 0.905/1.997 (0.314) | 0.153 | 0.093 / 0->0 / n/a | 0.308 (-0.906, 0.531) | 0.436/0.435/0.350 | 0.364 | 0.839 | pose FAIL / angle FAIL / root FAIL / feet INCONCLUSIVE / beat INCONCLUSIVE |
| wA/w302 | 0.638 (-0.058) | 1.113 | 0.416 | 63.324 (0.395) | 0.195/2.639 (0.037) | 0.232 | 0.036 / 0->0 / n/a | 0.167 (-1.776, 0.573) | 0.181/0.184/0.229 | 0.294 | 14.427 | pose FAIL / angle FAIL / root FAIL / feet INCONCLUSIVE / beat INCONCLUSIVE |
| wA/w303 | 0.524 (1.118) | 0.567 | 0.498 | 58.328 (0.475) | 1.497/19.702 (0.070) | 0.979 | 0.294 / 0->0 / n/a | 0.643 (1.827, 0.467) | 0.269/0.277/0.176 | 0.208 | 11.178 | pose FAIL / angle FAIL / root FAIL / feet INCONCLUSIVE / beat FAIL |
| wB/w401 | 0.153 (1.282) | 0.158 | 0.225 | 38.587 (0.676) | 1.327/3.366 (0.379) | 0.320 | 0.173 / 0->0 / n/a | 0.143 (-0.710, 0.476) | 0.319/0.320/0.355 | 0.790 | 3.138 | pose FAIL / angle FAIL / root FAIL / feet INCONCLUSIVE / beat FAIL |
| wB/w402 | 0.261 (0.568) | 0.282 | 0.325 | 43.284 (0.596) | 0.097/0.717 (0.271) | 0.289 | 0.012 / 0->0 / n/a | 0.222 (-1.135, 0.339) | 0.247/0.241/0.200 | 0.326 | 0.481 | pose FAIL / angle FAIL / root FAIL / feet INCONCLUSIVE / beat FAIL |
| wB/w403 | 0.436 (-0.848) | 0.446 | 0.414 | 56.814 (0.486) | 2.035/3.331 (0.279) | 0.252 | 0.069 / 0->0 / n/a | 0.154 (0.750, 0.312) | 0.339/0.343/0.220 | 0.144 | 5.238 | pose FAIL / angle FAIL / root FAIL / feet INCONCLUSIVE / beat FAIL |
| wC/w501 | 1.066 (-1.202) | 1.410 | 0.455 | 45.427 (0.562) | 0.345/10.212 (0.064) | 0.716 | 0.028 / 0->0 / n/a | 0.071 (-0.552, 0.427) | 0.268/0.261/0.087 | 2.366 | 1.599 | pose FAIL / angle FAIL / root FAIL / feet INCONCLUSIVE / beat FAIL |
| wC/w502 | 0.737 (0.251) | 0.901 | 0.457 | 56.075 (0.546) | 0.838/9.213 (0.078) | 1.163 | 0.052 / 0->0 / n/a | 0.308 (0.863, 0.497) | 0.678/0.673/0.299 | 0.274 | 4.946 | pose FAIL / angle FAIL / root FAIL / feet INCONCLUSIVE / beat FAIL |
| wC/w503 | 0.791 (-0.422) | 0.923 | 0.477 | 45.581 (0.597) | 0.425/2.612 (0.105) | 0.648 | 0.012 / 0->0 / n/a | 0.100 (-0.044, 0.496) | 0.306/0.305/0.670 | 0.165 | 2.401 | pose FAIL / angle FAIL / root FAIL / feet INCONCLUSIVE / beat FAIL |

**Aggregate:** camera-compensated motion-energy r median **0.305** (0.184-0.673), null z median **2.348** with **6/9** windows at z>=2. Root travel ratio median **0.105** (0.037-0.379) => the generated dancer keeps only ~10% of the original's horizontal travel.


## Metric notes and trust levels

**Pose agreement** is computed three ways so the camera hypothesis can be judged: `raw` (screen-space, hip-centred), `stab` (both clips camera-stabilised, one global yaw removed) and `rigid` (per-frame Kabsch = camera-invariant upper bound). If `stab` were much better than `raw`, camera motion would be the culprit; the table shows the actual delta.

**Joint angles** (elbow/knee/hip flexion, shoulder elevation, torso lean) are position-invariant but NOT foreshortening-invariant: a different body facing changes the 2-D angle, so these numbers carry a systematic bias when the two clips see the dancer from different angles.

**Root motion** uses the camera-stabilised hip trajectory (torso units). Because the motion condition (GVHMR) is estimated in a camera-relative frame and the guide mannequin is rendered in world coordinates, a camera pan in the original is *not* encoded in the condition; camera compensation is exactly what exposes that loss. `travel_ratio < 1` means the generated dancer travels less than the original.

**Footwork** is the least trustworthy block: the gown covers the ankles. Coverage (fraction of frames where both clips see both ankles) is stated per window and anything below 0.30 is reported as INCONCLUSIVE instead of FAIL.

**Beat** uses the original window's own audio onset envelope against the camera-compensated body-motion onset. If the audio has no periodic beat (inter-onset CV >= 0.5) the test is INCONCLUSIVE rather than FAIL.


## Nulls

Every metric with a null uses 30 replicates of an 8-frame block shuffle of the compared body-motion series (time reversal is reported in the JSON where used). `z` = (real - null mean)/null std; for errors a small z means the pairing is no better than shuffled.


## Cross-window negative control && does the pose metric discriminate?

gen(i) vs clip(j), i != j: median camera-compensated pose error **0.604** torso units over 72 pairs (rigid variant **0.423**, n=72).

Real pairings: stab median **0.524**, rigid median **0.416**. Ratio real/control: stab 0.868, rigid 0.983. NO DISCRIMINATION: real pairings are not meaningfully closer than gen(i)-vs-clip(j) (rigid ratio 0.983 > 0.85). At the skeleton level the generated dancer is as similar to a different dance as to the dance it was conditioned on; the absolute pose error is therefore not evidence of dance correspondence.


## Why the clip-side pose metric cannot decide (and what would)

The reference footage is a cinematic multi-role MV window, not a continuous full-body dance take: the clip-side dancer is fully in frame on a median **0.242** of frames (0.153-0.387), with cutaways to face/lips/feet/red cloth, inverted aerial frames (e.g. wB/w401 f24 in the montage is upside down) and heavy camera motion (flow solved on only a median 0.130 of frames). The generated side is one continuous, wide, fixed-camera shot of a single dancer. Under those conditions a frame-by-frame 2-D skeleton distance cannot isolate dance correspondence: the real pairings are not closer than gen(i)-vs-clip(j) (rigid ratio 0.983), so **R15 neither confirms nor refutes that the generated dancer performs the same choreography from the clip side** - the R04 guide-side evidence (gen->guide median 0.08-0.23 torso units, null z 2.4-7.2) remains the stronger statement. To decide clip-side sync one would need a continuous full-body reference (or 3-D/2-D lifting with camera solve per shot plus shot-level pairing), not this window.


## VERDICT - the R15 gate (agreed with the lead, implemented in `r15_gate.py`)

R15 is judged by a **combination of three blocks**, not by one correlation number:

| gate | what | threshold | role |
|---|---|---|---|
| **G1** | `gen -> guide` pose fidelity (median joint error, torso units, null z) | median <= **0.25** AND null z >= **2** | **primary evidence** |
| **G2** | camera-compensated motion energy `gen vs clip` | r >= **0.35** AND null z >= **2** | **necessary, NOT sufficient** |
| **G3** | root travel ratio gen/clip, costume tier, ankle visibility | none | **diagnostic only** |

G1 and G2 must both pass for an R15 PASS; G3 is reported for interpretation.

**Not gated:** clip-side pose agreement, clip-side joint angles, root-motion DTW and beat onset
match. Reason: on these windows the real pairings are not separable from the
`gen(i) vs clip(j)` control (rigid 0.416 vs 0.423, ratio **0.983**), because the reference footage
is cinematic - the dancer is fully in frame on a median **24%** of frames, with cutaways to
face/lips/feet/red cloth, inverted aerial frames (e.g. wB/w401 f24) and heavy camera motion. The
failure is in the reference, not proof that the generated dancer is not dancing.

**Why root travel ratio is small (median 10.5%) and is not a bug:** the motion condition is
estimated in a camera-relative frame and the procedural guide is rendered at a **fixed world
position**, so the original's camera/cross-floor travel cannot be represented. This is a
structural property of the pipeline, and is reported as a diagnostic rather than a failure.

Every null in this report is 30 replicates of an 8-frame block shuffle (seed 1234); G2's null is
**recomputed inside every `r15_gate.py` run** rather than reused from an older file.

Reproduce the gate: `D:\AI-Design\mocap\env\Scripts\python.exe r13\qc\r15_gate.py --tag wA,wB,wC`


### First full gate run (`r15_gate_all.json`, frozen nine windows)

| window | G1 med (z) | G2 r (z) | G3 root ratio / costume | overall |
|---|---|---|---|---|
| wA/w301 | 0.149 (5.33) PASS | 0.435 (2.92) PASS | 0.314 / strict | **PASS** |
| wA/w302 | 0.147 (7.01) PASS | 0.184 (1.29) FAIL | 0.037 / strict | FAIL |
| wA/w303 | 0.231 (7.39) PASS | 0.277 (1.98) FAIL | 0.070 / soft | FAIL |
| wB/w401 | 0.167 (4.69) PASS | 0.320 (1.92) FAIL | 0.379 / soft | FAIL |
| wB/w402 | 0.325 (1.87) FAIL | 0.241 (2.07) FAIL | 0.271 / soft | FAIL |
| wB/w403 | 0.204 (6.89) PASS | 0.343 (2.91) FAIL (r<0.35) | 0.279 / soft | FAIL |
| wC/w501 | 0.208 (3.32) PASS | 0.261 (2.42) FAIL | 0.064 / soft | FAIL |
| wC/w502 | 0.204 (1.58) FAIL | 0.673 (3.05) PASS | 0.078 / soft | FAIL |
| wC/w503 | 0.170 (3.22) PASS | 0.305 (2.79) FAIL | 0.105 / soft | FAIL |
| **summary** | **7/9 PASS** | **2/9 PASS** | diagnostic | **1/9 PASS** |

The gate is deliberately not tuned to make windows pass: G2 uses the pre-agreed r>=0.35 and z>=2,
so the frozen nine windows fail R15 as a batch (only w301 passes both blocks). The two G1 failures
are the already-known w402 (median 0.325 > 0.25) and w502 (z 1.58 < 2, i.e. no better than a
shuffled guide), matching the R04 findings. G2's near-misses (w303 z 1.98, w401 z 1.92, w403
r 0.343) are reported as FAIL rather than rounded up.


## Reproduce

```
D:\AI-Design\mocap\env\Scripts\python.exe r13\qc\r15_camera_compensate.py --tags wA,wB,wC
D:\AI-Design\mocap\env\Scripts\python.exe r13\qc\r15_dance_sync.py
```
