# Block A (wA) preflight — before any tela render is spent on it

**Date:** 2025-12-06 (Asia/Taipei) · **Scope:** `rd\r13\qc\` only · **Pose backend:** MediaPipe PoseLandmarker (tasks/IMAGE, `pose_landmarker_full.task`, CPU).

## 1. What the w301 clip actually is

`r14\windows\wA\w301\clip.mp4` = 1280x720, 124 frames, 24 fps, 5.166667 s, with audio.

Content fingerprint against `D:\AI-Design\mp4\oda\repro-spider-20261119\source.mp4`
(64x36 gray, mean absolute difference; and 24 fps RMS-envelope correlation):

| match | pixel MAD | audio-env r |
|---|---|---|
| **t = 47.000 s** | **0.28** | **+0.9815** |
| t = 46.958 s | 2.62 | +0.6990 |
| t = 47.042 s | 2.62 | +0.8268 |

⇒ w301 is exactly the t = 47.000 s window, i.e. the window that `r03_window_scan.py`
ranked #1 by score. No offset bug.

## 2. Measurability (same definitions as `r04_w04_qc.py`)

| quantity | w301 | w201 | w202 | w203 |
|---|---|---|---|---|
| clip pose found | 0.839 | (see report) | | |
| body in frame (8 key joints in-image, presence>0.3) | **0.508** | 0.556 | 0.411 | 0.468 |
| strict variant (ankle visibility > 0.5) | 0.145 | 0.218 | 0.056 | 0.129 |
| cleaner interpolated | **67/124 = 0.5403** | 57 (0.460) | 66 (0.532) | 67 (0.540) |
| usable (body ∧ ¬interpolated) | **40 = 0.323** | 54 (0.435) | 38 (0.306) | 46 (0.371) |

`w301\motion_clean_report.json`: `root_rate_max_deg 128.82`, `tilt_max_deg 64.35`,
`dyaw_max_deg 125.84`, `leg_conf_median 0.4401`, `runs_final [[0,33],[57,62],[77,86],[89,105]]`,
`action "interpolated"`. The cleaner replaced over half the window with interpolation, including
the first 34 frames.

## 3. Guide quality — this is the blocker

| metric | w301 guide | w201 guide |
|---|---|---|
| landmark visibility mean | **0.444** | 0.839 |
| CLAHE retry recovered frames | **0** | +6 |
| clip vs guide median (torso units) | **0.5937** | 0.3367 |
| clip vs guide rigid (camera azimuth removed) | **0.5829** | 0.3072 |
| null z | −0.49 | +1.28 |
| usable-frame median / rigid | 0.7405 / 0.5148 (**n = 2**) | 0.2261 |

The guide is the motion condition the generator is scored against *and* the ceiling for
`gen-vs-clip`. At rigid 0.58 the w301 guide misses the clip by more than w04's worst window
(w203 0.4549) and nearly 2× w201 (0.2261). With only n = 2 usable frames the floor is not even
estimable, so a `gen-vs-clip` number on this window would be uninterpretable.

## 4. Cut recount — the scan under-counted

`r03_window_scan.py` used "gray 32-bin histogram L1/2 ≥ 0.45" and reported `cut_count 0` for
t = 47.0. Recounting with ffmpeg `scene ≥ 0.20` on the same windows (block-relative seconds,
124-frame window):

| window | cuts per window | total | scan said |
|---|---|---|---|
| A 47.0 / 52.167 / 57.333 | 7 / 11 / 5 | 23 | 1 |
| A 45.0 / 50.167 / 55.333 | 5 / 8 / 9 | 22 | 1 |
| A 46.0 / 51.167 / 56.333 | 7 / 11 / 6 | 24 | 1 |
| B 92.0 / 97.167 / 102.333 | 6 / 12 / 3 | 21 | 6 |
| B 91.0 / 96.167 / 101.333 | 3 / 13 / 5 | 21 | 7 |
| A 48.0 (best single) | 8 | 8 | 0 |
| B 101.0 (best single) | 4 | 4 | 3 |
| C 150.0 (best single) | 3 | 3 | 0 |

At a 0.20 scene threshold **no window in A/B/C is cut-free**; block A t = 47 is *not* cleaner
than block B (23 vs 21 transitions). The scan's absolute cut counts are a lower bound; its
relative ordering (A before B) does not survive a second detector.

## 5. Conclusion

Block A at t = 47 is not a better acceptance window than w04/w201 on the two things that
actually decide whether a number is interpretable — body-in-frame rate and guide fidelity — and
it carries the same 54 % cleaner interpolation. Before rendering block A, the guide needs to
reach w201 quality (visibility ≳ 0.8, clip-vs-guide rigid ≲ 0.31). `gen-vs-clip` should stay a
diagnostic (report it with usable-frame count, cleaner fraction, and the clip-vs-guide ceiling),
never a gate, on this footage.

## 增補 v2（00:19）— conservative cleaner 版 guide 重測

lead 於 00:13:39–00:14:31 重寫了 wA 的三支 guide，cleaner 改 conservative（只殺整人翻倒 tilt>55° 或
root 瞬移 >45°/frame，壞幀用 HOLD 而非 slerp）。以下為新 guide 的實測，與 v1 並列：

| 窗 | guide det (v1→v2) | cleaner 插值 (v1→v2) | usable 幀 | clip→guide 全片 rigid (n) | clip→guide usable rigid (n) |
|---|---|---|---|---|---|
| w301 | 0.444 → **0.573** | 0.5403 → **0.2823** | 40 → **49** | 0.5829 (14) → **0.4446 (21)** | 0.5148 (2) → **0.2914 (9)** |
| w302 | 0.677 → **0.371** | 0.7258 → **0.3065** | 24 → 38 | 0.5394 (25) → **0.4979 (17)** | (~0.60) (5) → 0.7292 (8) |
| w303 | 0.419 → 0.419 | 0.4516 → 0.4516 | 38 | — → 0.5328 (16) | — → 0.4432 (8) |

判讀：

1. **w301 全面改善**：插值率砍半、可用幀 +22%、全片地板 −24% ⇒ **值得用它重渲 tela**（prompt 仍鎖長裙）。
2. **w302 矛盾**：插值率大幅下降（0.726→0.307）、全片地板小幅改善，但 guide 偵測率從 0.677 掉到 0.371、
   usable-frame 地板從 ~0.60 升到 0.729 ⇒ HOLD 策略讓可用幀的姿態更歪。**先目視 guide v2 w302 再決定是否重渲**。
3. **w303 沒變**（cleaner 0.4516）：它的問題在服裝（waist red 0.101 / skin 0.820 = 胸衣＋全裸腰），
   不是 guide；重渲時 prompt/negative 必須加「胸衣、肚兜、露臍、腰鏈、兩件式」。

三支 tela 都是 v1 guide 的產物，因此 `r04_wA_metrics.json` 的 gen→guide 是「舊 gen vs 新 guide」，
**不可當驗收**，只能當趨勢（w301 0.192、w302 0.4695、w303 0.3014）。重渲後再跑
`r04_w04_qc.py --mode windows --dir "r14\windows\wA" --tag wA` 才是可比的一輪。
