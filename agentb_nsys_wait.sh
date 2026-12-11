#!/bin/bash
# agentb_nsys_wait.sh — wait for GPU free (no foreign tela.exe), then run nsys profile with retries.
set -u
NSYS="/c/Program Files/NVIDIA Corporation/Nsight Systems 2026.1.3/target-windows-x64/nsys.exe"
LOG=D:/AI-Work/tela-wt-b/agentb_prof.log
REP=D:/AI-Work/tela-wt-b/agentb_prof_baseline
cd /d/AI-Work/tela-wt-b/native/build/sm89
export TELA_MODELS=D:/AI-Work/tela/models

for attempt in 1 2 3 4 5 6 7 8; do
  # wait until no tela.exe has been running for 90 consecutive seconds
  # (peer batch launches next shot within seconds of the previous one ending)
  quiet=0
  while [ $quiet -lt 5 ]; do
    if tasklist 2>/dev/null | grep -q 'tela\.exe'; then quiet=0; else quiet=$((quiet+1)); fi
    sleep 20
  done
  # also wait until GPU memory is nearly free
  for i in $(seq 1 30); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' \r')
    [ "${used:-9999}" -lt 500 ] && break
    sleep 10
  done
  echo "=== nsys attempt $attempt at $(date) ===" >> "$LOG"
  "$NSYS" profile -t cuda,nvtx --force-overwrite true -o "$REP" \
    ./tela.exe render --preset anyflow2-ref2va --quant dit=int8 --quant text=int8 \
    --size 1344x768 --frames 124 --seed 42 --audio generate \
    --ref D:/AI-Work/h3-speed-o87/agent-c/keyframes/kf0_0.1s.png \
    --prompt @D:/AI-Work/tela-wt-b/agentb_prompt.txt \
    -o D:/AI-Work/tela-wt-b/agentb_prof_baseline.mp4 >> "$LOG" 2>&1
  rc=$?
  echo "NSYS_ATTEMPT_${attempt}_EXIT=$rc" >> "$LOG"
  if [ $rc -eq 0 ] && [ -f "$REP.nsys-rep" ]; then
    # verify the report actually contains CUDA kernel rows
    rows=$("$NSYS" stats --report cuda_gpu_kern_sum --format csv --force-export true "$REP.nsys-rep" 2>/dev/null | grep -c ',')
    echo "NSYS_ATTEMPT_${attempt}_KERNEL_ROWS=$rows" >> "$LOG"
    if [ "${rows:-0}" -gt 5 ]; then
      echo "NSYS_OK" >> "$LOG"
      exit 0
    fi
  fi
  sleep 30
done
echo "NSYS_FAILED" >> "$LOG"
exit 1