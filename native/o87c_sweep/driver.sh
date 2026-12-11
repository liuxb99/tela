#!/usr/bin/env bash
# O87 Agent C sweep driver: runs each config sequentially, waiting for GPU
# free (gpu_mutex wait) before each. Appends to results.jsonl via sweep_runner.
set -u
cd "$(dirname "$0")"
PY=/c/Python314/python.exe
MUT="python D:/AI-Work/tela-wt-e/scripts/o87_batch/gpu_mutex.py"
R="sweep_runner.py"
FAILLOG=failures.txt
: > "$FAILLOG"

run() {
  local name="$1"; shift
  echo "=== [$(date +%H:%M:%S)] waiting GPU ===" >> driver.log
  $MUT wait --timeout 3600 >> driver.log 2>&1
  echo "=== [$(date +%H:%M:%S)] START $name ===" >> driver.log
  if $PY "$R" --name "$name" "$@" >> driver.log 2>&1; then
    echo "OK $name" >> driver.log
  else
    echo "FAIL $name rc=$?" >> "$FAILLOG"
    echo "FAIL $name" >> driver.log
  fi
}

# ---- Phase 1: 960x544x124f streaming/pinned/prefetch sweep (INT8 stack) ----
run s0_base_auto   --size 960x544 --frames 124
run s1_vb6gb       --size 960x544 --frames 124 --extra "--vram-budget 6gb"
run s2_vb5gb       --size 960x544 --frames 124 --extra "--vram-budget 5gb"
run s3_vb4gb       --size 960x544 --frames 124 --extra "--vram-budget 4gb"
run s4_pin_off     --size 960x544 --frames 124 --setenv H3_HOST_PIN_LIMIT_MB=0
run s5_preload_on  --size 960x544 --frames 124 --extra "--preload-codecs on"
run s6_ram20gb_spill --size 960x544 --frames 124 --extra "--ram-budget 20gb --spill-dir D:/AI-Work/tela-wt-c/native/o87c_sweep/spill"

# ---- Phase 2: fixed-spec 1344x768x124f + audio + MP4, INT8 vs INT4 ----
run t0_int8_base   --size 1344x768 --frames 124
run t1_int4_dit    --size 1344x768 --frames 124 --extra "--checkpoint minimax-h3-ref2va-int4.safetensors --quant dit=w4a8 --lora anyflow2_h3_ref2va_33b_4step_bf16.safetensors:1.0:branch"
run t2_int4_full   --size 1344x768 --frames 124 --extra "--checkpoint minimax-h3-ref2va-int4.safetensors --quant dit=w4a8 --quant text=int4 --lora anyflow2_h3_ref2va_33b_4step_bf16.safetensors:1.0:branch"

echo "=== [$(date +%H:%M:%S)] ALL DONE ===" >> driver.log
touch SWEEP_DONE