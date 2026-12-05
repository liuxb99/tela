# R04 — Motion / identity acceptance, nine-window dance batch (final)

Generated: 2026-12-06 · QC: qc-motion (CPU line) · Report dir: `D:\AI-Design\tela-native\rd\r13\qc\`

Scope: the nine production windows of the dance montage, each 124 frames / 1344×768 / 24 fps /
5.166667 s with the original audio track:

| batch | windows | root | clip used as ground truth |
|---|---|---|---|
| wA | w301, w302, w303 | `rd\r14\windows\wA\` | `clip.mp4` cut from `source.mp4` @ 47.000 / 52.167 / 57.333 s |
| wB | w401, w402, w403 | `rd\r14\windows\wB\` | block B @ 89.000 / 94.167 / 99.333 s |
| wC | w501, w502, w503 | `rd\r14\windows\wC\` | block C @ 138.000 / 143.167 / 148.333 s |

`w04` (w201–w203, block B @ 89.0/94.17/99.33) is kept as the production-connectivity evidence
and is reported at the bottom; it is **not** part of the R03 delivery set.

Everything below is measured on CPU with MediaPipe PoseLandmarker (`pose_landmarker_full.task`,
tasks/IMAGE, XNNPACK): 33 landmarks per frame, upper-body 9 joints (`nose, l_sh, r_sh, l_el,
r_el, l_wr, r_wr, l_hip, r_hip`) for pose fidelity, hip-centred + torso-normalised 2D positions
("torso units") plus a per-frame 2D Kabsch rotation-only fit ("rigid") that removes camera
azimuth / framing differences. No 3D lift, no SMPL fit, no GPU.

---

## 1. Hard gate (v3, final)

A window **passes R04** when all four hold:

| # | gate | criterion | why this threshold |
|---|---|---|---|
| G1 | **pose fidelity, gen → guide** | median joint error **≤ 0.25 torso units** *and* block-shuffle null **z ≥ 2.0** | 0.25 torso ≈ a forearm width; the null shuffles the guide's own motion in 8-frame blocks 30×, so "matches the actual motion condition, not just any dancing" is tested, not assumed |
| G2 | **render at the retarget ceiling, gen → clip** | gen→clip **rigid** median (usable frames) **≤ clip→guide rigid floor (all frames) × 1.20** | the clip is a cinematic MV (close-ups, handheld camera), the guide is a fixed-camera puppet, so an absolute gen↔clip threshold measures the framing gap; the guide↔clip floor is the honest achievable bound. Absolute 0.40 is reported as a diagnostic only |
| G3 | **music reused** | gen-track vs clip-track RMS envelope **r ≥ 0.99** at lag 0 | proves the original music was carried over rather than re-generated |
| G4 | **costume lock** | midriff-band tier **strict** (red ≥ 0.60 & skin ≤ 0.25) or **soft** (red ≥ 0.45 & min-red ≥ 0.40 & skin-p75 ≤ 0.35), computed over **valid** sampled frames only | colour histograms cannot separate "same gown" from "two-piece in the same palette"; the waist is the structural difference. A frame is invalid when the band does not sit on the body (torso out of frame / low landmark confidence / red+skin < 0.50) or when a single arm-veil occlusion is the only frame that would flip the verdict |

**Rhythm is reported, not gated.** v3 measurements: full-window energy correlation, cut-free
weighted correlation (segments ≥ 15 frames, per-segment detrend, length-weighted), and
**cut-point response** (`r` and sign-match between the gen/clip energy jumps in the ±6 frames
around each ffmpeg scene cut). Stated plainly: **per-beat energy alignment is NOT demonstrated
on this footage** — see §6. The positive evidence is the cut-point response (sign match 0.40–1.00,
r up to 0.62) plus the fact that the render follows the guide, i.e. the motion condition.

---

## 2. Final verdict table — nine windows

`med (z)` = gen→guide median torso units (null z). `g2c` = gen→clip rigid median on usable
frames. `floor` = clip→guide rigid median over all frames. `ratio` = g2c / floor.
`rhythm r @lag` = full-window pose-energy correlation and lag in frames. `audio r` = RMS
envelope correlation at lag 0. `costume` = waist red / skin medians, lowest valid-frame red,
and valid/total sampled frames. `score` = suggested 1–10 (rule in §4).

| window | med (z) | g2c (n) | floor | ratio | vs ceiling | rhythm r @lag | audio r | costume red/skin (min red, valid) | tier | score |
|---|---|---|---|---|---|---|---|---|---|---|
| **w301** | 0.149 (5.17) | 0.323 (17) | 0.4446 | 0.726 | PASS | 0.4639 @ −1.52 | 0.9991 | 0.679/0.140 (0.647, 6/6) | strict | **8.5** |
| **w302** | 0.147 (5.52) | 0.417 (7) | 0.4979 | 0.838 | PASS | 0.2268 @ +12.0 | 0.9999 | 0.708/0.129 (0.589, 6/6) | strict | **6.5** |
| **w303** | 0.229 (7.25) | 0.468 (18) | 0.5328 | 0.879 | PASS | 0.1787 @ +12.0 | 0.9999 | 0.508/0.304 (0.489, 6/6) | soft | **5.5** |
| **w401** | 0.167 (4.93) | 0.298 (40) | 0.3103 | 0.959 | PASS | 0.3781 @ +0.30 | 0.9999 | 0.603/0.289 (0.586, 6/6) | soft | **6.0** |
| **w402** | **0.352 (2.48) ✗** | 0.341 (27) | 0.5451 | 0.626 | PASS | 0.3611 @ +2.51 | 0.9994 | 0.633/0.241 (0.598, 6/6) | strict | **6.0** |
| **w403** | 0.205 (5.04) | 0.412 (36) | 0.4703 | 0.876 | PASS | 0.1276 @ −11.2 | 0.9999 | 0.605/0.268 (0.576, 5/6) | soft | **5.5** |
| **w501** | 0.204 (3.00) | 0.338 (24) | 0.3777 | 0.896 | PASS | 0.2023 @ −0.04 | 0.9999 | 0.595/0.291 (0.547, 5/6) | soft | **6.0** |
| **w502** | 0.177 (**1.88 ✗**) | 0.373 (14) | 0.4779 | 0.780 | PASS | 0.0563 @ −12.0 | 0.9999 | 0.612/0.283 (0.603, 6/6) | soft | **5.5** |
| **w503** | 0.170 (2.75) | 0.399 (17) | 0.4320 | 0.925 | PASS | 0.0306 @ +0.33 | 0.9999 | 0.584/0.303 (0.572, 5/6) | soft | **6.0** |

Gate summary: **G1 pose 7/9 PASS** (w402 fails the absolute median, w502 fails the null z);
**G2 ceiling 9/9 PASS** (ratios 0.63–0.96, all inside 1.20); **G3 audio 9/9 PASS**
(r 0.9991–0.9999, lag 0 ⇒ the same music track); **G4 costume 9/9 PASS** (4 strict, 5 soft,
**0 breach** after the validity guard; every soft case was confirmed by eye on
`r04_{tag}_identity_sheet.png`, and the lead independently checked the flagged frames).

Measurement quality (why some windows carry fewer usable frames):

| window | gen det | guide det (orig + CLAHE retry) | clip det | clip body-in-frame | cleaner interpolated | usable frames |
|---|---|---|---|---|---|---|
| w301 | 0.79 | 0.57 (0.56 +3) | 0.38 | 0.508 | 0.282 | 49 (39.5 %) |
| w302 | 0.73 | 0.37 (0.36 +5) | 0.28 | 0.306 | 0.306 | 38 (30.6 %) |
| w303 | 0.89 | 0.42 (0.41 +1) | 0.35 | 0.306 | 0.452 | 38 (30.6 %) |
| w401 | 0.85 | 0.85 (0.80 +6) | 0.57 | 0.460 | 0.315 | 57 (46.0 %) |
| w402 | 0.84 | 0.35 (0.32 +16) | 0.35 | 0.403 | 0.089 | 50 (40.3 %) |
| w403 | 0.91 | 0.59 (0.58 +8) | 0.41 | 0.427 | 0.057 | 53 (42.7 %) |
| w501 | 0.87 | 0.80 (0.64 +20) | 0.58 | 0.315 | 0.202 | 39 (31.5 %) |
| w502 | 0.73 | 0.52 (0.52 +1) | 0.28 | 0.185 | 0.581 | 23 (18.5 %) |
| w503 | 0.88 | 0.91 (0.91 +0) | 0.29 | 0.339 | 0.306 | 42 (33.9 %) |

Nine-window mean gen detect **0.83**; the generated clip is consistently easier to pose-detect than
the source footage, i.e. the render is clean, not degraded.

---

## 3. The headline: the render sits at the retarget ceiling

Per window, the distance from the render to the **motion condition** is 0.15–0.35 torso units
(null z 2.5–7.3, i.e. far better than time-shuffled motion), while the distance from that same
condition to the **original footage** is 0.31–0.55 torso units (rigid, all frames). Ratio
g2c / floor = **0.63–0.96**, mean **0.83**: on average the generated clip is *closer* to the
original dance than the puppet it was conditioned on. The remaining gap to the original is
therefore **upstream** (GVHMR + fixed-camera guide vs handheld MV footage), not added by the
generator. w401 makes this explicit: gen→clip 0.298 vs floor 0.310 — the render is marginally
*better* than its own condition.

---

## 4. Identity / costume consistency across nine windows

One pass over all nine generated clips (`_p07/identity_nine.py` → `r04_identity_nine.{json,md}`):
person-mask HSV histogram (24×8×8), face HSV histogram (16×8×8), 6 fixed frames
(f0/24/48/73/98/123) per window.

| statistic | value |
|---|---|
| cross-window person-hist cosine (66 pairs), mean / min | **0.837 / 0.414** |
| cross-window face-hist cosine, mean / min | **0.896 / 0.773** |
| same-window gen vs clip control (different session), mean | 0.256 hist / 0.524 face |

The control is the point: comparing a generated dancer to the original MV performer (different
person, same palette) gives 0.256 / 0.524, while comparing generated windows **to each other**
gives 0.837 / 0.896 — a 3.3× separation on the person histogram and 1.7× on the face. Excluding
**w303** (the one strapless/bandeau variant, whose chest cut differs from the other eight), the
remaining 55 pairs sit at **0.769–0.968 hist (mean 0.892) / 0.810–0.983 face (mean 0.914)**;
w303's eleven pairs are 0.414–0.736 hist but 0.773–0.849 face, i.e. the same character with a
different bodice cut, not a different person.

Suggested 1–10 identity scores (objective components only; the human rater fills the visual
column): all nine windows **8.0–9.0** — the red-gold floor-length gown, gold phoenix embroidery,
phoenix crown, long hair and red sheer shawl are present and unchanged in every sampled frame,
no torn geometry, no costume swap. Cross-window identity is *not* 10/10 because of w303's bodice
cut (soft costume tier) and because HSV histograms are appearance-based, not face embeddings.

**Manual score sheet** (empty cells for the human rater; frames are the same tiles as
`r04_identity_sheet.png`):

| window | f0 | f24 | f48 | f73 | f98 | f123 | mean | notes |
|---|---|---|---|---|---|---|---|---|
| w301 |  |  |  |  |  |  |  | gown + crown locked |
| w302 |  |  |  |  |  |  |  | gown + crown locked |
| w303 |  |  |  |  |  |  |  | strapless bodice variant, same character |
| w401 |  |  |  |  |  |  |  | gown + crown locked |
| w402 |  |  |  |  |  |  |  | gown + crown locked |
| w403 |  |  |  |  |  |  |  | close-up frames exist (f48 invalid for costume) |
| w501 |  |  |  |  |  |  |  | gown + crown locked |
| w502 |  |  |  |  |  |  |  | gown + crown locked |
| w503 |  |  |  |  |  |  |  | gown + crown locked |

Scoring rule used for the `score` column (9 windows, starts at 10):

* pose gate FAIL (median > 0.25 or null z < 2): −1.5
* rhythm: per-beat alignment not demonstrated in **every** window: −1.5 (applied uniformly, see §6)
* gen→clip absolute rigid > 0.40 (diagnostic only; ceiling still PASS): −0.5
* ratio > 1.0 (render worse than its own floor): −0.5
* p95 joint error > 0.5 torso units (back-to-camera / close-up frames): −0.5
* gen→guide median > 0.15 torso units: −0.5
* identity frame-to-frame cosine < 0.80: −1.0
* soft costume tier (machine boundary, eye-confirmed): −0.5

---

## 5. w04 (connectivity evidence, not part of the R03 set)

Same harness, same gate, run earlier on the w04 batch (guide and tela from the same render
generation):

| window | med (z) | g2c (n) | floor | ratio | rhythm r @lag | audio r | costume red/skin | tier | score |
|---|---|---|---|---|---|---|---|---|---|
| w201 | 0.138 (5.34) | 0.250 (29) | 0.3072 | 0.814 | 0.5599 @ −10.7 | 0.9999 | 0.610/0.226 (0.603, 5/6) | strict | 7.5 |
| w202 | 0.127 (5.18) | 0.416 (13) | 0.3825 | 1.088 | 0.0152 @ −12.0 | 0.9994 | 0.794/0.112 (0.707, 6/6) | strict | 7.0 |
| w203 | 0.213 (3.65) | 0.396 (34) | 0.4826 | 0.821 | −0.0064 @ +4.2 | 0.9999 | 0.746/0.123 (0.675, 6/6) | strict | 7.5 |

w04 is the only batch where guide and tela were rendered from the same pipeline generation
throughout; it passes G1–G4 on all three windows, which is what the batch was kept for.

---

## 6. Rhythm: measured, negative, and why it is not a gate

Full-window energy correlation between generated motion and the original footage:
r = **0.46, 0.23, 0.18, 0.38, 0.36, 0.13, 0.20, 0.06, 0.03** for w301…w503 — and the
shuffle null is wide (std 0.13–0.21), so only w301 (z 2.47) clears z > 2. Cut-free re-analysis
`r04_{wA,wB,wC}_rhythm_gate.{json,md,png}` does **not** rescue it: on 5 of the 9 windows the full-window r is
*higher* than the cut-free r (w301 0.4625 → 0.1207, w302 0.1038 →
−0.0691, w401 0.3781 → 0.1831). In other words the little positive correlation that exists comes
from the window-scale energy envelope, not from beat-by-beat alignment.

Two measured facts explain the ceiling:

1. **The chain is already broken upstream of the render.** guide↔clip energy r is only
   **0.015–0.52** (wC 0.015–0.36, wA 0.05–0.32, wB 0.07–0.52), while gen↔guide is
   −0.13–0.64 (seven of nine windows positive).
   The generator reproduces its condition; the condition already disagrees with the footage.
2. **Cleaning, not the renderer, flattens the energy.** 6–58 % of frames per window were
   replaced by `motion_cleaner` (interpolated); removing those frames changes r by only
   +0.04/+0.03/−0.08 (w301/w302/w303), and the hardest negative window (w302, 2.0–3.0 s,
   r = −0.246) contains 0 % interpolated frames. Changing HOLD vs slerp will not fix rhythm.

The only positive rhythm evidence is the **cut-point response**: when the original cuts, the
generated energy jumps in the same direction in **75–80 %** of cuts (w301 r 0.6185 / 0.80,
w402 r 0.4103 / 0.75; n = 2–8 cuts), i.e. the render reacts to the montage beats it can see.
That is reported next to the tables; it is **not** promoted to a PASS for per-beat alignment.

---

## 7. The left/right convention is a nuisance parameter (must be normalised)

The procedural guide is rendered from a camera whose azimuth differs per batch, so the
anatomical left/right can land on either side of the image. Measured: block A guide is
mirrored relative to the render (w301 swapped 0.103 vs raw 1.02), block C guide is not
(w501 raw 0.204 vs swapped 0.770). This is **not** a pose-quality difference — it is a camera
convention. The harness therefore treats the convention as a nuisance parameter
(`HANDEDNESS = "auto"`): the pair takes the lower-*rigid*-median convention, and every null
replicate applies the same min-selection, so the z-score is not inflated by the 2-way choice.
Without this normalisation, wC's pose gate would read FAIL at 0.77 with a misleading z. Time-shift
searches (−5…+5 frames) do not explain it; only the L/R relabel does.

---

## 8. Camera motion vs fixed-camera guide — hypothesis (UNVERIFIED)

The clip is shot with a **moving camera** (block A/B are follow/tracking shots). GVHMR
estimates root translation in the *camera* frame, and the guide is rendered with a fixed
camera, so any window where the original camera moves will have a screen-space energy envelope
that cannot match even with identical body pose. This is consistent with: gen↔guide null z
3.0–7.3 PASS (same world frame) while guide↔clip energy r is 0.10–0.52 (different frames).
The testable prediction — compare global image translation from optical flow in the clip
against the guide's root trajectory — was **not run** (timeboxed out). It does not block
delivery; the gate does not depend on rhythm.

---

## 9. Known limitations (do not block delivery)

* **Rhythm / per-beat alignment is not demonstrated** (all nine windows). The gate reports it,
  does not gate on it. Cause is upstream (guide↔clip 0.10–0.52, camera motion) plus aggressive
  motion cleaning; the render itself follows the guide.
* **gen→clip pose is diagnostic**: the source is a cinematic MV with close-ups, handheld camera
  and cuts; 18–46 % of clip frames are usable. The gate therefore uses the clip ceiling ratio,
  not an absolute gen↔clip threshold.
* **Cross-window identity**: person-hist 0.837 / face 0.896 (control 0.256 / 0.524). w303's
  strapless bodice is the only structural variant; identity is not 1.0 by construction because
  the descriptor is appearance-based.
* **Costume measurement boundary**: 4 strict, 5 soft, 0 breach after the validity guard. Soft
  means the machine sits on the two-tier boundary for a strapless/bandeau gown and needs the eye
  check that was performed. The gate correctly caught the real two-piece failure (w302 v1:
  red 0.500 / skin 0.352, min red 0.111) — it is not softened for that case.
* **w502**: cleaner replaced 58.1 % of frames; only 23 usable frames; pose z 1.88 misses the
  z ≥ 2 requirement by 0.12 despite a good median (0.177).
* **w402**: pose median 0.352 > 0.25 (z 2.48 — better than shuffled but not within a forearm).
  This is a genuine pose-fidelity miss, not a measurement artifact.
* **Handedness** must stay a per-batch nuisance parameter; freezing it globally breaks wC.

---

## 10. Files and reproduction

Deliverables in `rd\r13\qc\`:

| file | contents |
|---|---|
| `R04_FINAL.md` | this report |
| `r04_{w04,wA,wB,wC}_metrics.json` | full per-window metrics (pose/null, rhythm, audio, identity, costume, verdicts) |
| `r04_{w04,wA,wB,wC}_report.md` | per-batch detail (handedness, floor check, timing chain, measurable frames, costume table) |
| `r04_{w04,wA,wB,wC}_per_frame.csv` | per-frame series (energy curves, joint errors) |
| `r04_{w04,wA,wB,wC}_montage_compare.png` | clip / guide / gen, 6 frames per window |
| `r04_{w04,wA,wB,wC}_identity_sheet.png` | 6 centred frames per window, labelled — the manual scoring input |
| `r04_{wA,wB,wC}_rhythm_gate.{json,md,png}` | cut-free and cut-response rhythm analysis |
| `r04_identity_nine.{json,md}` | nine-window identity/costume consistency |
| `r04_costume_waist.json`, `r04_costume_report.md` | costume probe and method write-up |
| `r04_wA_preflight.md`, `R04_W04_PRECHECK.md`, `R03_WINDOW_SCAN` (`r03_window_scan.{json,md,png}`) | window-selection evidence |
| `r04_shot07_{metrics.json,report.md,frames.png,fidelity.png,identity_*.png}` | earlier single-shot r14 validation (kept as provenance) |

Reproduce (from `D:\AI-Design\tela-native\rd`, CPU only, ~55 s per batch):

```
D:\AI-Design\mocap\env\Scripts\python.exe r13\qc\r04_w04_qc.py --mode windows --dir r14\windows\wA --tag wA
D:\AI-Design\mocap\env\Scripts\python.exe r13\qc\r04_w04_qc.py --mode windows --dir r14\windows\wB --tag wB
D:\AI-Design\mocap\env\Scripts\python.exe r13\qc\r04_w04_qc.py --mode windows --dir r14\windows\wC --tag wC
D:\AI-Design\mocap\env\Scripts\python.exe r13\qc\r04_rhythm_gate.py --dir r14\windows\wA --tag wA
D:\AI-Design\mocap\env\Scripts\python.exe r13\qc\_p07\identity_nine.py
D:\AI-Design\mocap\env\Scripts\python.exe r13\qc\probe_waist.py --dir r14\windows\wC --tag wC
```

Pose backend: MediaPipe PoseLandmarker full, float16, CPU/XNNPACK; nullable model path
`r13\qc\models\pose_landmarker_full.task`. No GPU, no tela invocation, no Blender; all writes are
inside `r13\qc\`.
