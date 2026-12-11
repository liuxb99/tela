# scripts/o87_bench — O87 QA harness (Agent D)

QA-only tooling (Python). The formal execution environment remains the native
`tela.exe` engine; this harness drives it, verifies outputs, and records results.

## Contents

| File | Purpose |
|---|---|
| `o87_bench.py` | Main harness: runs shots from `bench_shots.json` with GPU mutex, per-stage timing parse, VRAM sampling, ffprobe verify (size/frames/audio sync ±0.15s), seed-determinism check (per-frame md5 via ffmpeg framemd5), results → `RESULTS/o87.jsonl` (BENCH_SPEC v1 schema, `agent:"d"`). |
| `bench_shots.json` | Shot definitions: T1/T2/T3 per BENCH_SPEC + AnyFlow2 ref2va chained shot. Fixed spec: `--preset anyflow2-ref2va --quant dit=int8 --quant text=int8 --spark on --audio generate`, seed 42124, standard prompt. |
| `gpu_mutex.py` | Copied verbatim from Agent E (`tela-wt-e/scripts/o87_batch/`) — lock file `D:\AI-Work\tela\.gpu.lock`, Strata probe, nvidia-smi busy check (util ≥20% or VRAM ≥1500MiB). |

## Usage

```bash
# dry run (show commands, no GPU)
python o87_bench.py run --dry-run

# single T3 fixed-spec run
python o87_bench.py run --only t3

# T3 twice, same seed → frame-hash determinism check
python o87_bench.py run --only t3 --determinism

# all shots
python o87_bench.py run

# custom output dir / results file / skip mutex
python o87_bench.py run --only t2 --out-dir DIR --results PATH --no-mutex
```

Exit codes: `0` all PASS · `1` some FAIL · `2` config error.

## Stage timing sources

Parsed from engine stdout log:

- `ready in X s` → `load_s` (model load / cold start)
- `stages prompt_ms=… sound_ms=… sample_ms=… decode_ms=…` → `te_s`, `sound_s`, `dit_total_s`, `vae_decode_s`
- `[tela:perf] enc=…s dit=…s vae=…s total=…s peak_mib=N` → `enc_s`, `dit_s`, `engine_total_s`, `engine_peak_mib`
- `clip i=… encode_ms=… sample_ms=… decode_ms=…` → `encode_s`

Per-step DiT timings exist only via the C API progress callback
(`TELA_STAGE_STEP_X0`); the CLI does not log them, so `dit_steps` stays `[]`
and `attn_s` is `UNKNOWN` — no estimation is fabricated (BENCH_SPEC rule).

## Notes

- Frame-count drift vs requested (audio-driven alignment, e.g. 124→125) is
  recorded as a WARNING, not a FAIL — per task instruction, record actuals.
- Engine binary is borrowed read-only from the wt-e build
  (`D:/AI-Work/tela-wt-e/native/build/sm89/tela.exe`); wt-d has no native build.
- Results append to `D:/AI-Work/h3-speed-o87/RESULTS/o87.jsonl`.
