# O87 — `tela serve` HTTP API Integration

How to run and integrate the tela HTTP server on O87, and how the batch
pipeline's GPU mutex treats it. Verified against `native/apps/tela/serve/`
(upstream v0.5.19, worktree `D:/AI-Work/tela-wt-e` @ `857a995`).

## 1. Starting the server

```bash
# O87 convention: port 18765 (upstream default is 127.0.0.1:8765)
TELA_MODELS=D:/AI-Work/tela/models \
  D:/AI-Work/tela-wt-a/native/build/sm89/tela.exe serve --port 18765
```

- Default bind: `127.0.0.1` (loopback only). `--listen host:port` for full control.
- `--port <p>` / `--listen <addr>` (see `tela serve --help`).
- Weights stay warm between jobs (prefix caches, 0 MiB VRAM drift); `POST /free`
  parks VRAM without stopping the server (~0.5 s restore).
- Startup-only options: `reset`, `device`, `models`, `spill_dir`, `ram_budget`
  (cannot be set per-request via `"options"`).

## 2. Endpoint map

| Endpoint | Mode | Purpose |
|---|---|---|
| `GET /livez` | sync | liveness (`{"status":"ok","alive":true}`) |
| `GET /readyz` | sync | readiness gate |
| `GET /health` | sync | status, GPU name, VRAM free/total, queue counts, residency |
| `GET /metrics` | sync | Prometheus text (renders, jobs_queued, jobs_in_progress, requests_total, tela_ready) |
| `GET /v1/models` | sync | installed `.safetensors` checkpoints in active model roots |
| `GET /v1/models/{id}` | sync | single checkpoint card |
| `POST /v1/videos` | async `202` | enqueue video job (JSON or multipart) |
| `GET /v1/videos` | sync | list jobs (`limit` 1..100, `after`, `order asc|desc`) |
| `GET /v1/videos/{id}` | sync | poll job: `queued` \| `in_progress` \| `completed` \| `failed`, `progress` 0..100 |
| `GET /v1/videos/{id}/content` | sync | download completed `video/mp4` |
| `GET /v1/videos/{id}/events` | SSE | progress events stream |
| `DELETE /v1/videos/{id}` | sync | **cancel** a queued/running job |
| `POST /v1/images/generations` | sync | image generation |
| `POST /v1/images/edits` | sync | reference-conditioned edit / masked inpaint |
| `POST /render` *(deprecated)* | sync | legacy shim (`prompt` + `out` path) |

### `/health` response shape (used by the GPU mutex)

```json
{
  "status": "ok",            // ok | loading | draining
  "ok": true, "ready": true,
  "version": "...", "abi_version": "...",
  "gpu": "NVIDIA GeForce RTX 4060 Laptop GPU",
  "vram_free_mb": 7800, "vram_total_mb": 8188,
  "preload_codecs": true,
  "renders": 3,
  "jobs_queued": 0, "jobs_in_progress": 0,
  "residency": {"aux_resident": true, "spill_bytes": 0, "...": "..."}
}
```

`status != "ok"` ⇒ loading/draining; `jobs_queued + jobs_in_progress > 0` ⇒ busy.

## 3. Enqueue + poll + cancel (curl)

```bash
BASE=http://127.0.0.1:18765

BODY=$(jq -n '{
  prompt: "A red fox trots through a forest clearing, golden morning light",
  size: "960x544", frames: 124, seed: 42124, audio: "generate",
  options: ["preset=anyflow2-ref2va", "quant=dit=int8", "quant=text=int8"]
}')
curl -fsS -X POST "$BASE/v1/videos" -H "Content-Type: application/json" -d "$BODY"
# -> 202 {"id":"vid_...","status":"queued",...}   (503 + Retry-After: 5 when queue full)

VID=vid_...
curl -fsS "$BASE/v1/videos/$VID"          # poll: status/progress
curl -fsS -o out.mp4 "$BASE/v1/videos/$VID/content"
curl -fsS -X DELETE "$BASE/v1/videos/$VID"   # cancel

# reference-conditioned (tail-frame chaining): multipart with input_reference
curl -fsS -X POST "$BASE/v1/videos" \
  -F prompt="Continuation: the same red fox keeps trotting" \
  -F size=960x544 -F frames=124 -F seed=42125 \
  -F input_reference=@s01_tail.png \
  -F "options[]=preset=anyflow2-ref2va"
```

HTTP gotchas (from `skills/tela/tasks/serve.md`):

- **Literal `"prompt"` strings only** — `@/path` file expansion is CLI-only;
  read files client-side (`jq --rawfile`).
- **`Content-Length` required on every POST except `/free`** — chunked encoding
  rejected (max body 64 MiB). Never pipe `jq | curl --data-binary @-`; capture
  `BODY=$(jq ...)` and pass `-d "$BODY"`.

## 4. GPU mutex interaction

`tela serve` holds its weights resident, so while it runs the nvidia-smi probe
in `scripts/o87_batch/gpu_mutex.py` sees `vram_used > busy_vram_mb` (1500 MiB)
and reports the GPU busy. Consequences:

- The batch orchestrator **waits** (poll 10 s) before each shot while serve is
  loaded — it will not OOM-race the server.
- To run batch + serve concurrently on 8 GB, either:
  1. `POST /free` the server between batch shots (parks VRAM, ~0.5 s restore), or
  2. start `tela serve` with a reduced `--vram-budget`/spill config and raise
     `busy_vram_mb` in the shot-list `gpu` block, or
  3. keep them time-multiplexed (recommended on the 4060 8 GB laptop):
     batch owns the GPU; serve is for interactive/Strata-side use.
- Strata (`:8080`) and tela serve (`:18765`) are both probed: Strata via its
  own `/health`, the lock file via `O_CREAT|O_EXCL`. See
  `docs/O87_PRODUCTION.md` §2 for the full mutex design.

## 5. Relationship to the batch pipeline

`o87_batch.py` drives `tela render` **as a subprocess** (not through serve):
one process per shot gives deterministic retry semantics, per-attempt VRAM
sampling, and clean GPU handoff to Strata. Use `tela serve` when you need
warm-weight interactive/HTTP jobs; use `o87_batch` for unattended multi-shot
production. Both share the same engine binary and `TELA_MODELS` root, and both
respect the same `.gpu.lock`.