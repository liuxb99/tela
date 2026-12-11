#!/usr/bin/env bash
# agentb_qkvauto_run.sh — wait for a free GPU, then run the auto-policy
# validation render (default settings, rebuilt binary with small-L2
# resolve_qkv_chunk policy). Retries preflight failures up to N times.
# Usage: bash agentb_qkvauto_run.sh [max_attempts] [log]
set -u
cd /d/AI-Work/tela-wt-b
MAXA="${1:-30}"
LOG="${2:-agentb_qkvauto.log}"
EXE=./native/build/sm89/tela.exe
for attempt in $(seq 1 "$MAXA"); do
  U=$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader)
  UTIL=$(echo "$U" | cut -d, -f1 | tr -d ' %')
  MEM=$(echo "$U" | cut -d, -f2 | tr -d ' MiB')
  echo "[agentb] attempt=$attempt gpu=($U)" >> "$LOG"
  if [ "$UTIL" -lt 5 ] && [ "$MEM" -lt 1000 ]; then
    echo "[agentb] GPU free, launching render" >> "$LOG"
    TELA_MODELS=D:/AI-Work/tela/models "$EXE" render \
      --preset anyflow2-ref2va --quant dit=int8 --quant text=int8 \
      --size 1344x768 --frames 124 --seed 42 --audio generate \
      --ref D:/AI-Work/h3-speed-o87/agent-c/keyframes/kf0_0.1s.png \
      --prompt @D:/AI-Work/tela-wt-b/agentb_prompt.txt \
      -o D:/AI-Work/tela-wt-b/agentb_qkvauto.mp4 >> "$LOG" 2>&1
    RC=$?
    echo "[agentb] render exit=$RC attempt=$attempt" >> "$LOG"
    if [ "$RC" -eq 0 ]; then echo "[agentb] DONE" >> "$LOG"; exit 0; fi
    # preflight OOM? retry after cooling down; other failure? give up
    if tail -15 "$LOG" | grep -q "out of memory"; then
      echo "[agentb] preflight OOM, retrying in 40s" >> "$LOG"
      sleep 40
      continue
    fi
    echo "[agentb] non-OOM failure, stopping" >> "$LOG"
    exit "$RC"
  fi
  sleep 30
done
echo "[agentb] TIMEOUT after $MAXA attempts" >> "$LOG"
exit 2