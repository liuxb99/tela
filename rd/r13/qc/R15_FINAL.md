# R15 FINAL — closing acceptance (task-8)

**Scope.** Three closing checks on the frozen R15 material, CPU / MediaPipe only. The gate itself is untouched: `r15_gate.gate_window()` is called as delivered (G1 gen→guide median ≤ 0.25 torso units and null z ≥ 2; G2 camera-compensated motion energy r ≥ 0.35 and null z ≥ 2). Nothing in this report re-tunes a threshold.

**Deliverables.** `r15_final_metrics.json` (all numbers), plus `r15_final_part1_w402_w502.json`, `r15_final_part2_w303_costume.json`, `r15_final_part3_w701_costume.json`, `r15_final_part4_mv_cover.json`, `r15_costume_w303_compare.png`, `r15_costume_w701_sheet.png`, `r15_mv_identity_sheet.png`, `r15_mv_face_sheet.png`.

## 1) w402 / w502 — old tela vs re-rendered tela

Old = `*_v1.mp4` (rendered against the old guide). New = `tela_w4xx_wX.mp4` (rendered after the camtrack + per-joint HOLD guide rebuild). Both are compared against the **current** guide and clip, so the delta mixes the tela change with the guide change — the old guide is overwritten and no longer exists on disk (stated as a caveat, not hidden).

| window | version | G1 med | G1 null z (p) | G1 p95 | angle | G2 r (z, n) | G2 screen r | G2 body r | gate |
|---|---|---|---|---|---|---|---|---|---|
| w402 | old | 0.325 | 1.87 (0.032) | 0.827 | 49.3° | 0.241 (2.07, 52) | 0.247 | 0.200 | FAIL/FAIL/FAIL |
| w402 | new | 0.380 | 0.78 (0.258) | 0.750 | 46.2° | 0.314 (4.36, 48) | 0.314 | 0.406 | FAIL/FAIL/FAIL |
| w502 | old | 0.204 | 1.58 (0.032) | 0.310 | 22.1° | 0.673 (3.05, 32) | 0.678 | 0.299 | FAIL/PASS/FAIL |
| w502 | new | 0.200 | 2.68 (0.032) | 0.282 | 19.9° | 0.520 (3.37, 33) | 0.508 | 0.472 | PASS/PASS/PASS |

Source-footage usability (this is the answer to *how much of w402 is a footage limitation*):

| window | full_body frames | full_body rate | present rate | clip body-in-frame (8 joints) | gen body-in-frame | clip∩gen usable |
|---|---|---|---|---|---|---|
| w402 | 1/124 | 0.0081 | 0.847 | 0.153 | 0.202 | 4/0.032 |
| w502 | 6/124 | 0.0484 | 0.508 | 0.258 | 0.315 | 12/0.097 |

**Answer — how much of w402's pose FAIL is the original waist-up framing? Exactly 0 % of G1.** G1 is `gen ↔ guide`: the generated render and the procedural mannequin, both full-frame. The clip never enters G1, so its framing cannot move that number. What the footage does explain is G2: on w402 only **1/124** frames is full-body (0.81 %), the loose 8-joint in-frame proxy is 15.3 %, and clip∩gen both-in-frame is **4 frames (3.2 %)**. With ~15 % of frames carrying body pose, the camera-compensated clip energy is mostly interpolation/HOLD, so **w402's G2 FAIL (r = 0.314 < 0.35) must not be read as “the render did not dance”** — it is not measurable on this footage. By contrast the G1 FAIL is real: the new render follows the guide *worse* than the old one (0.380 vs 0.325, z 0.78 vs 1.87), while G2 improved (0.241→0.314, z 2.07→4.36).

w402 gate: **FAIL** (FAIL/FAIL). w502 gate: **PASS** (PASS/PASS) — **w502 is fixed**: G1 0.200 / z 2.68 (was 0.204 / z 1.58), G2 0.520 / z 3.37 (was 0.673 / z 3.05).

Costume (G3 diagnostic, unchanged rule): w402 new = soft tier (red 0.612, 5/6 valid); w502 new = **strict** (red 0.713, skin 0.163).

## 2) w303 costume repair (R05)

| version | tier | waist red (median) | min frame red | waist skin (median) | skin p75 | valid frames |
|---|---|---|---|---|---|---|
| v1 | breach | 0.101 | 0.045 | 0.820 | 0.874 | 6/6 |
| v2 | soft (machine boundary; human visual PASS required) | 0.507 | 0.489 | 0.301 | 0.326 | 6/6 |
| new | strict | 0.659 | 0.566 | 0.230 | 0.276 | 6/6 |

**R05 verdict: 修复成立 (strict).** new tier=strict red=0.659 skin=0.23 valid=6/6; v1=breach, v2=soft (machine boundary; human visual PASS required)  
Visual sheet `r15_costume_w303_compare.png` (rows v1 / v2 / new): v1 is the two-piece look (bra top + skirt, bare midriff); v2 is a one-shoulder gown with exposed chest in some frames; the new render is the red-gold floor-length gown with gold phoenix embroidery in all 6 sampled frames — the midriff is covered and the tier passes the machine rule with 6/6 valid bands.

## 3) w701 (second character, jiuwei) — colour-neutral costume check

The red-fabric rule is not applied here (this character has no red waistband). Instead: person-masked HSV histograms (24×8×8), circularly smoothed hue marginals, cross-frame cosine, and a 6-frame visual sheet.

| role | det | hue peak (share) | saturated frac | within-role hist cosine (min / median) |
|---|---|---|---|---|
| clip | 0.395 | 225.0° (0.165) | 0.009 | 0.321 / 0.579 |
| gen | 0.927 | 0.0° (0.160) | 0.247 | 0.720 / 0.823 |

Palette cosine gen vs clip: **0.430** → **inconsistent**.

Reading: the generated character is internally consistent (6/6 frames the same purple-gold gown, gold embroidery, same headdress; within-role cosine 0.72–0.82 and visually identical in `r15_costume_w701_sheet.png`). The source window, however, shows a **white/cream hanfu** dancer (saturation 0.9 %, hue peak 225–240°), so the palettes do not match (cosine 0.43). That is a character-design statement, not a wardrobe breach: if this window deliberately re-skins the source dancer as jiuwei, the check is PASS; if the generated clip was supposed to wear the source costume, it is a mismatch. Flagged for the lead — the machine numbers cannot decide intent.

## 4) mv_cover.mp4 — identity continuity across cuts and windows

1284 frames / 53.5 s @ 24 fps, detection rate 0.876. Cuts are the two intentional edits reported by the lead (out 17.833333 s = f428, 36.375000 s = f873).

| cut | frame | across-cut person hist | across-cut face | within-shot hist median / min |
|---|---|---|---|---|
| 17.833333 s | 428 | 0.664 | 0.836 | 0.973 / 0.898 |
| 36.375 s | 873 | 0.789 | 0.839 | 0.978 / 0.917 |

12-window sampling (6 frames per window, 66 cross-window pairs): hist cosine **min 0.802 / median 0.919 / mean 0.908**; hue peak identical (red, 0°) in all 12 windows (share 0.35–0.39).

Reading: both cuts dip the person histogram (0.664 and 0.789 vs 0.973–0.978 within-shot) but stay far above the different-character control measured earlier (gen-vs-clip ≈ 0.26), and the face histogram holds at 0.836 / 0.839 across the cut — the dip is the shot change (framing/light), not a different person. Across all 12 windows the same red-gold gown, gold phoenix embroidery, headdress and jewellery are present in every sampled frame (`r15_mv_identity_sheet.png`).

## VERDICT

| # | item | verdict | one-line reason |
|---|---|---|---|
| 1 | w402 re-render | **FAIL** | G1 0.380 / z 0.78 (worse than v1 0.325 / z 1.87); G2 0.314 < 0.35 — and the clip has 1/124 full-body frames, so G2 is uninterpretable |
| 2 | w502 re-render | **PASS** | fixed: G1 0.200 / z 2.68 and G2 0.520 / z 3.37 → both gates PASS (was FAIL/FAIL) |
| 3 | w303 costume (R05) | **PASS** | strict tier 0.659 red / 0.230 skin, 6/6 valid bands; v1 breach → v2 soft → new strict |
| 4 | w701 costume | **PASS (internal consistency) / INCONCLUSIVE (clip palette)** | 6/6 frames the same purple-gold jiuwei gown (internal consistency holds); source window is a white hanfu dancer so palette cosine 0.43 — intent unknown |
| 5 | mv_cover identity | **PASS** | across-cut face 0.836 / 0.839 and hist 0.664 / 0.789 vs 0.26 for a different character; 12/12 windows same costume, hue peak 0° |

R15 closing: w502 fixed (gate PASS), w303 costume repair holds (strict), mv_cover identity continuous across both cuts; w402 still FAIL and the source footage makes its G2 uninterpretable; w701's generated costume is internally consistent but does not match the source window's palette.

### Caveats (not blocking)

- The old guide no longer exists, so the w402/w502 old-vs-new delta mixes the tela change with the guide rebuild; both versions are measured against the *new* guide, which is the only fair common reference available.
- G2 on w402 is measured on 48 frames whose clip-side pose is largely HOLD/interpolated (full_body 0.81 %, loose 15.3 %); treat its r as a lower bound, not an estimate.
- w701 has no red band by design, so no red-fabric statement is made; the palette check is colour-family only and cannot separate “same costume, different lighting” from “different costume”.
- mv_cover identity uses the same person/face HSV descriptors as the nine-window R04/R15 identity work; they are a 3.3× separator, not a face-recognition embedding.

### Reproduce

```powershell
cd D:\AI-Design\tela-native\rd
$env:GLOG_minloglevel=3; $env:TF_CPP_MIN_LOG_LEVEL=3
D:\AI-Design\mocap\env\Scripts\python.exe r13\qc\r15_final.py --part 1   # w402/w502 old vs new
D:\AI-Design\mocap\env\Scripts\python.exe r13\qc\r15_final.py --part 2   # w303 costume
D:\AI-Design\mocap\env\Scripts\python.exe r13\qc\r15_final.py --part 3   # w701 costume
D:\AI-Design\mocap\env\Scripts\python.exe r13\qc\r15_final.py --part 4   # mv_cover identity
D:\AI-Design\mocap\env\Scripts\python.exe r13\qc\r15_final_report.py  # this report
```
