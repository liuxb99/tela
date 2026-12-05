# R04 / R11 dance-motion fidelity QC

Generated: 2026-12-05T22:32:50+0800  |  harness: `D:\AI-Design\tela-native\rd\r13\qc\motion_qc.py`  |  runtime 89.2s

**Pose backend**: MediaPipe PoseLandmarker (tasks API, IMAGE mode), `pose_landmarker_full.task` float16, CPU/XNNPACK. 33 landmarks per frame, stateless (deterministic, no temporal smoothing that could invent continuity).

**Null model**: source stream block-time-shuffled (8-frame blocks, N=30, seed=1234) + full time-reversal.

## Calibration controls (read these first)

| shot | SELFTEST same clip @832x480: ang r | pos r | joint dist |
|---|---|---|---|
| 1 | 0.935 | 0.968 | 0.015 |
| 2 | 0.894 | 0.929 | 0.021 |
| 3 | 0.871 | 0.924 | 0.035 |
| 4 | 0.945 | 0.949 | 0.021 |
| 6 | 0.835 | 0.789 | 0.074 |

Cross-shot floor (source of one shot vs generated of another): angle r = 0.016, joint distance = 0.459 torso units.

The selftest is the sensitivity ceiling (same content must score high); the cross-shot floor is what 'no shared choreography' looks like.

## Scoreboard

| shot | det src/gen | ang r | spear ang | pos r | joint dist | null p5 | lag ms | IoU skel | rhythm r (guide.wav) | amp ratio | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| 01 | 1.00/0.60 | 0.137 | 0.112 | 0.066 | 0.317 | 0.352 | -361 | 0.185 | 0.191 | 6.96 | **FAIL** |
| 02 | 0.99/0.99 | 0.389 | 0.448 | 0.424 | 0.193 | 0.245 | +160 | 0.275 | 0.143 | 2.96 | **FAIL** |
| 03 | 0.63/0.81 | 0.036 | -0.060 | 0.204 | 0.295 | 0.259 | -126 | 0.119 | 0.317 | 1.26 | **FAIL** |
| 04 | 0.98/0.82 | 0.178 | 0.185 | 0.068 | 0.543 | 0.552 | +426 | 0.146 | 0.103 | 2.83 | **FAIL** |
| 05 | 0.61/0.01 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | **UNMEASURABLE** |
| 06 | 0.58/0.61 | 0.196 | 0.203 | 0.092 | 0.250 | 0.343 | +410 | 0.214 | 0.122 | 2.10 | **FAIL** |

## Null / control detail

| shot | real ang r | null mean±std | null p95 | z | p_perm | real joint dist | null jd mean±std | jd p5 | reversed ang r | reversed jd |
|---|---|---|---|---|---|---|---|---|---|---|
| 01 | 0.101 | 0.005±0.051 | 0.084 | 2.58 | 0.032 | 0.317 | 0.387±0.025 | 0.352 | -0.035 | 0.410 |
| 02 | 0.406 | -0.013±0.080 | 0.130 | 5.00 | 0.032 | 0.193 | 0.282±0.021 | 0.245 | -0.193 | 0.319 |
| 03 | 0.120 | 0.002±0.063 | 0.092 | 0.54 | 0.387 | 0.295 | 0.299±0.027 | 0.259 | 0.027 | 0.274 |
| 04 | 0.123 | -0.010±0.052 | 0.084 | 3.60 | 0.032 | 0.543 | 0.610±0.028 | 0.552 | -0.045 | 0.594 |
| 06 | 0.144 | 0.017±0.085 | 0.147 | 2.10 | 0.065 | 0.250 | 0.413±0.036 | 0.343 | 0.040 | 0.319 |

## PASS/FAIL thresholds

| metric | rule | how measured | why this cut |
|---|---|---|---|
| `metric` | rule | definition | justification |
| `metric` | rule | definition | justification |
| `metric` | rule | definition | justification |
| `metric` | rule | definition | justification |
| `metric` | rule | definition | justification |
| `metric` | rule | definition | justification |
| `metric` | rule | definition | justification |
| `metric` | rule | definition | justification |

## Per-shot detail

### shot 01

- pose detect rate source 1.00 / generated 0.60
- angle Pearson 0.137 / Spearman 0.112 over 16/16 features (~99 frames each); position Pearson 0.066 over 30/32
- joint distance 0.3169 torso units vs null p5 0.3521 (reversed 0.4104)
- skeleton IoU 0.1854 (null mean 0.1952, vs broken guide None); silhouette IoU 0.3037
- phase lag -361 ms (-8.67 frames); energy corr 0.151 at best lag vs -0.038 at zero; pixel-motion lag +12 ms
- rhythm vs guide.wav: r(src)=-0.2174 r(gen)=0.1907 lag=306.5 ms, beat hit gen 0.125 vs src 0.125
- rhythm vs source music: r(src)=-0.2174 r(gen)=0.1907 lag=306.5 ms, beat hit gen 0.125 vs src 0.125
- motion amplitude gen/src = 6.962
- verdict: pose=FAIL, phase=FAIL, geometry=PASS, rhythm=FAIL, plausible_dance=FAIL, overall=FAIL

### shot 02

- pose detect rate source 0.99 / generated 0.99
- angle Pearson 0.389 / Spearman 0.448 over 12/16 features (~122 frames each); position Pearson 0.424 over 26/32
- joint distance 0.193 torso units vs null p5 0.2453 (reversed 0.3187)
- skeleton IoU 0.2752 (null mean 0.1846, vs broken guide None); silhouette IoU 0.3909
- phase lag +160 ms (+3.85 frames); energy corr 0.565 at best lag vs 0.446 at zero; pixel-motion lag -1 ms
- rhythm vs guide.wav: r(src)=-0.0468 r(gen)=0.1428 lag=-191.4 ms, beat hit gen 0.167 vs src None
- rhythm vs source music: r(src)=-0.0468 r(gen)=0.1428 lag=-191.4 ms, beat hit gen 0.167 vs src None
- motion amplitude gen/src = 2.964
- verdict: pose=PASS, phase=FAIL, geometry=PASS, rhythm=FAIL, plausible_dance=PASS, overall=FAIL

### shot 03

- pose detect rate source 0.63 / generated 0.81 / guide 0.21
- angle Pearson 0.036 / Spearman -0.060 over 16/16 features (~74 frames each); position Pearson 0.204 over 30/32
- joint distance 0.2948 torso units vs null p5 0.2593 (reversed 0.2737)
- skeleton IoU 0.119 (null mean 0.1176, vs broken guide 0.0332); silhouette IoU 0.6355
- phase lag -126 ms (-3.01 frames); energy corr 0.398 at best lag vs 0.217 at zero; pixel-motion lag +10 ms
- rhythm vs guide.wav: r(src)=-0.1172 r(gen)=0.3171 lag=-0.7 ms, beat hit gen 0.167 vs src None
- rhythm vs source music: r(src)=-0.1172 r(gen)=0.3171 lag=-0.7 ms, beat hit gen 0.167 vs src None
- motion amplitude gen/src = 1.262
- verdict: pose=FAIL, phase=FAIL, geometry=FAIL, rhythm=FAIL, plausible_dance=PASS, overall=FAIL

### shot 04

- pose detect rate source 0.98 / generated 0.82 / guide 0.22
- angle Pearson 0.178 / Spearman 0.185 over 16/16 features (~87 frames each); position Pearson 0.068 over 30/32
- joint distance 0.5435 torso units vs null p5 0.5523 (reversed 0.5944)
- skeleton IoU 0.1458 (null mean 0.1397, vs broken guide 0.0452); silhouette IoU 0.4377
- phase lag +426 ms (+10.22 frames); energy corr 0.545 at best lag vs 0.397 at zero; pixel-motion lag -69 ms
- rhythm vs guide.wav: r(src)=0.1118 r(gen)=0.1031 lag=139.9 ms, beat hit gen 0.143 vs src 0.286
- rhythm vs source music: r(src)=0.1118 r(gen)=0.1031 lag=139.9 ms, beat hit gen 0.143 vs src 0.286
- motion amplitude gen/src = 2.828
- verdict: pose=FAIL, phase=FAIL, geometry=PASS, rhythm=FAIL, plausible_dance=PASS, overall=FAIL

### shot 05

- **UNMEASURABLE**: pose backend cannot track the human in one of the clips (source det 0.61, generated det 0.01); the clip is either not on screen or too degraded for landmark detection
- pixel-only: lag 362.3 ms, motion-energy corr 0.1642, amplitude ratio 0.0

### shot 06

- pose detect rate source 0.58 / generated 0.61
- angle Pearson 0.196 / Spearman 0.203 over 11/16 features (~74 frames each); position Pearson 0.092 over 24/32
- joint distance 0.2501 torso units vs null p5 0.3434 (reversed 0.3187)
- skeleton IoU 0.2141 (null mean 0.1685, vs broken guide None); silhouette IoU 0.4847
- phase lag +410 ms (+9.83 frames); energy corr 0.710 at best lag vs 0.166 at zero; pixel-motion lag -125 ms
- rhythm vs guide.wav: r(src)=-0.1988 r(gen)=0.1223 lag=-180.4 ms, beat hit gen 0.125 vs src None
- rhythm vs source music: r(src)=-0.1988 r(gen)=0.1223 lag=-180.4 ms, beat hit gen 0.125 vs src None
- motion amplitude gen/src = 2.104
- verdict: pose=FAIL, phase=FAIL, geometry=PASS, rhythm=FAIL, plausible_dance=PASS, overall=FAIL

## Files

- `montage_shot01.png` — source | guide | generated (skeleton overlay)
- `montage_shot02.png` — source | guide | generated (skeleton overlay)
- `montage_shot03.png` — source | guide | generated (skeleton overlay)
- `montage_shot04.png` — source | guide | generated (skeleton overlay)
- `montage_shot06.png` — source | guide | generated (skeleton overlay)
- `motion_qc.json` — every number above, machine-readable
- `motion_qc.py` — this harness; `_probe*.py` are the step-by-step probes
