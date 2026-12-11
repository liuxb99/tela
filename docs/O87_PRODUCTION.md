# O87 Production — Batch Rendering Pipeline

Agent E deliverable: multi-shot continuous generation, tail-frame chaining,
auto-claiming, failure retry, resume, metrics/reporting, and GPU mutual
exclusion with the Strata service.

- Worktree: `D:/AI-Work/tela-wt-e` (branch `o87/agent-e-batch`)
- Scripts: `scripts/o87_batch/` (orchestrator + GPU mutex + shot-list generator)
- Engine: `tela render` (MiniMax-H3 AnyFlow2 4-step Ref2VA INT8)
- HTTP API: see `docs/O87_SERVE_API.md`

---

## 1. Architecture

```
shot-list JSON ──> o87_batch.py (orchestrator)
                     │
                     ├─ GpuMutex: wait until GPU quiet + acquire lock
                     │    signals: nvidia-smi probe ─ Strata :8080 probe ─ lock file
                     │
                     ├─ per shot:
                     │    build_cmd()  -> tela render --ref <prev tail>:WxH ...
                     │    run_shot()   -> subprocess + VRAM sampler thread
                     │    verify_shot()-> ffprobe size/frames/audio checks
                     │    extract_tail()-> ffmpeg -sseof -0.1 -frames:v 1 -q:v 2
                     │    retry x2, exponential backoff (30s, 60s)
                     │    append metrics.jsonl + update state.json + REPORT.md
                     │
                     └─ release lock
```

Outputs per run directory (`D:/AI-Work/h3-speed-o87/agent-e/batch_runs/<batch>/`):

| File | Purpose |
|---|---|
| `sNN.mp4` | rendered shot |
| `sNN_tail.png` | last frame (ffmpeg tail extraction), feeds shot N+1 `--ref` |
| `state.json` | resume state: per-shot status/attempts/e2e/VRAM/verify |
| `metrics.jsonl` | one JSON record per attempt (e2e, VRAM peak, Strata state, verify, log tail) |
| `REPORT.md` | rewritten after every shot — summary table + failures |
| `logs/sNN.attemptK.log` | full engine stdout/stderr per attempt |

## 2. GPU mutex design (vs Strata)

The laptop has one RTX 4060 8 GB. Two consumers can race for VRAM:
the Strata service (`:8080`) and tela renders. `gpu_mutex.py` implements
three cooperating signals; the orchestrator waits on all of them before each
shot and releases afterwards:

1. **Strata HTTP probe** — `GET http://127.0.0.1:8080/health`. Connection
   refused ⇒ Strata down ⇒ not busy. A 200 body with `busy`/`generating`/
   nonzero `queue` ⇒ busy. Probe timeout 3 s.
2. **nvidia-smi probe** — `nvidia-smi --query-gpu=utilization.gpu,memory.used`.
   Busy if `util > busy_util_pct` (default 20 %) **or** `vram_used >
   busy_vram_mb` (default 1500 MiB). This catches any other renderer
   (ComfyUI, a stray `tela.exe`) even when Strata is down.
3. **Lock file** — `D:/AI-Work/tela/.gpu.lock`, created `O_CREAT|O_EXCL`
   (atomic on Windows), holding `{pid, host, ts, label}`. Stale locks are
   broken when the PID is dead or the lock is older than `stale_lock_s`
   (default 7200 s). Optional Windows named mutex `Global\tela.gpu.o87`
   (`"named_mutex": true` in the shot-list `gpu` block) for kernel-level
   cross-session exclusion.

Wait loop: poll every `poll_s` (default 10 s) until quiet, up to
`acquire_timeout_s` (default 14400 s). The lock is held for the whole batch
(`--mutex-mode batch`, default) so Strata cannot interleave mid-chain;
`--mutex-mode shot` releases/reacquires between shots for fairer sharing.

Failure semantics: if the mutex cannot be acquired in time, the batch exits
code 2 without touching the GPU. Engine crashes mid-render are caught by the
VRAM sampler + retry logic, not by the mutex.

Manual use:

```bash
python scripts/o87_batch/gpu_mutex.py probe                 # status of all 3 signals
python scripts/o87_batch/gpu_mutex.py acquire --timeout 60  # blocking acquire
python scripts/o87_batch/gpu_mutex.py release
```

## 3. Tail-frame chaining (continuity)

Per `skills/tela/tasks/minimax-h3/ref2v.md`: image refs are encoded with
`--ref <path>[:<size>]`; a `:WxH` suffix scales the ref to a pixel cap and
preserves aspect. We pass the previous shot's tail at exactly the output size
(`--ref sNN_tail.png:960x544`), so the engine sees an unscaled, same-geometry
reference — subject/scene/light stay locked, only the prompt advances.

Tail extraction (exact spec command):

```bash
ffmpeg -y -sseof -0.1 -i sNN.mp4 -frames:v 1 -q:v 2 sNN_tail.png
```

Chain rules:

- Shot 1 (`"ref": null`) seeds the scene text-only.
- Shots 2..N default to `chain: true` → ref = previous tail automatically.
- A shot with explicit `"ref": "<file>"` breaks out of the chain.
- If a chained shot fails all retries, downstream chained shots are marked
  `blocked` (no tail to build on); `--keep-going` renders them text-only.
- Resume: a shot is skipped when `state.json` says `done` **and** its mp4
  (and tail, if chained) exist on disk. `--force` re-renders anyway.

## 4. Retry / backoff / resume

- `--max-retries 2` (default) ⇒ up to 3 attempts per shot.
- Backoff: `backoff_base_s * 2^(attempt-1)` (default 30 s, 60 s), and the
  GPU mutex is re-acquired before each retry.
- `TELA_OVERWRITE=1` is exported so retries overwrite instead of name-bumping.
- Per-attempt timeout `timeout_s` (default 3600 s); on timeout the process
  tree is killed (`taskkill /T /F`) and counted as a failed attempt.
- Every attempt appends to `metrics.jsonl` (including Strata before/after
  state, VRAM peak, verify result, log tail) — nothing is lost on crash.

## 5. Usage

```bash
# generate shot lists (deterministic)
python scripts/o87_batch/gen_shotlists.py

# dry run (prints commands, probes mutex, no GPU)
python scripts/o87_batch/o87_batch.py --shots scripts/o87_batch/shots_10.json --dry-run

# real run (waits for GPU quiet, then renders s01..s10)
python scripts/o87_batch/o87_batch.py --shots scripts/o87_batch/shots_10.json

# resume after crash / partial run — completed shots are skipped
python scripts/o87_batch/o87_batch.py --shots scripts/o87_batch/shots_10.json

# 40-shot stress test
python scripts/o87_batch/o87_batch.py --shots scripts/o87_batch/shots_40.json \
  --out-dir D:/AI-Work/h3-speed-o87/agent-e/batch_runs/o87-40shot-stress

# subset / force / borrowed binary
python scripts/o87_batch/o87_batch.py --shots ... --only s03,s04 --force
python scripts/o87_batch/o87_batch.py --shots ... --engine-bin D:/AI-Work/tela-wt-a/native/build/sm89/tela.exe
```

Exit codes: `0` all requested shots ok · `1` some failed/blocked · `2` config/mutex error.

### Shot-list JSON schema

```jsonc
{
  "batch": "o87-10shot-continuity",
  "engine": {
    "tela_bin": "D:/AI-Work/tela-wt-a/native/build/sm89/tela.exe",
    "models_dir": "D:/AI-Work/tela/models",
    "env": {"TELA_MODELS": "D:/AI-Work/tela/models"}
  },
  "defaults": {                       // per-shot keys override these
    "size": "960x544", "frames": 124, "seed_base": 42124,
    "preset": "anyflow2-ref2va",      // Singularity ref2va ckpt + AnyFlow2 4-step LoRA
    "quant": ["dit=int8", "text=int8"],
    "audio": "generate", "vram_budget": "auto", "timeout_s": 3600
  },
  "gpu": {
    "lock_file": "D:/AI-Work/tela/.gpu.lock",
    "strata_urls": ["http://127.0.0.1:8080/health"],
    "busy_util_pct": 20, "busy_vram_mb": 1500,
    "poll_s": 10, "stale_lock_s": 7200
  },
  "shots": [
    {"id": "s01", "prompt": "...", "seed": 42124, "ref": null},
    {"id": "s02", "prompt": "Continuation: ...", "seed": 42125, "chain": true}
  ]
}
```

Per-shot overrides: `size` (WxH, multiples of 32), `frames` (17k+5 cadence
preferred: 5/22/…/124/…/651), `seed`, `preset`, `checkpoint`, `quant[]`,
`lora`, `sampler`, `steps`, `knots`, `shift`, `cfg`, `spark`, `ref`
(file path or `null`), `audio`, `vram_budget`, `ram_budget`, `spill_dir`,
`timeout_s`, `extra_args[]`, `chain`.

## 6. Engine binary

`shots_*.json` borrows `D:/AI-Work/tela-wt-a/native/build/sm89/tela.exe`
(read-only; built from the identical `native/` source — wt-a HEAD = wt-e
HEAD `857a995` + a docs-only commit). To build in place:

```bat
scripts\o87_build.bat   (vcvars64 VS18 + cmake --preset sm89 -DTELA_TESTS=OFF + ninja, target tela-cli)
```

then set `engine.tela_bin` to `D:/AI-Work/tela-wt-e/native/build/sm89/tela.exe`
or pass `--engine-bin`.

## 7. Known failure modes

| Symptom | Cause | Fix |
|---|---|---|
| `FATAL: engine binary not found` | borrowed build missing | rebuild (`o87_build.bat`) or `--engine-bin` |
| mutex waits forever | Strata/other renderer never goes idle | check `gpu_mutex.py probe`; raise `acquire_timeout_s` |
| shot fails, downstream `blocked` | tail frame missing | re-render the failed shot; chain resumes automatically |
| `verify: audio stream missing` | `--audio generate` failed silently | rerun with `--force`; check engine log |
| frames ≠ expected ±2 | engine rounding on off-cadence `--frames` | use 17k+5 cadence values |
| stale lock blocks acquire | crashed holder | auto-broken after `stale_lock_s` or dead-PID check |