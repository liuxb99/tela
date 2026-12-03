#!/usr/bin/env bash
# R04 量化四臂對拍：dense 基線（spark off、step-cache 默認 off）、固定 seed/prompt/knots默認/規格
set -u
BUILD=/d/AI-Design/tela-native/native/build/sm120
LOGD=/d/AI-Design/tela-native/rd/logs
OUTD=/d/AI-Design/tela-native/rd/out
MODELS="D:/Comfy-Desktop/ComfyUI-Shared/models"
DM="$MODELS/diffusion_models"
PROMPT="a white dove taking flight over a calm lake at sunrise, cinematic"
COMMON="--models \"$MODELS\" --frames 124 --size 1344x768 --steps 6 --seed 42 --audio none --spark off --prompt \"$PROMPT\""

# 全程 GPU 取樣（15s，帶時間戳）
( while :; do echo "$(date +%H:%M:%S),$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits)"; sleep 15; done > "$LOGD/r04-gpu.log" ) &
GPULOG=$!

run_arm() { # $1=arm $2=ckpt $3..=extra args
  local name="$1" ckpt="$2"; shift 2
  echo "### ARM $name start=$(date +%H:%M:%S) ckpt=$ckpt extras=$*"
  local t0=$(date +%s)
  ( cd "$BUILD" && eval ./h3.exe render $COMMON --checkpoint "\"$ckpt\"" "$@" -o "$OUTD/r04_$name.mp4" ) > "$LOGD/r04_$name.log" 2>&1
  local rc=$?; local wall=$(( $(date +%s) - t0 ))
  echo "render_exit=$rc wall_s=$wall" >> "$LOGD/r04_$name.log"
  grep -m1 -i "W4A4\|W4A8\|NVFP4\|int8\." "$LOGD/r04_$name.log" || echo "NO_QUANT_BANNER" >> "$LOGD/r04_$name.log"
  grep "tela:perf" "$LOGD/r04_$name.log" | tail -1
  echo "  -> exit=$rc wall=${wall}s $(tail -1 "$LOGD/r04_$name.log")"
}

run_arm A_int8    "$DM/minimax_h3_ref2va_pruned_int8_convrot.safetensors"
run_arm B_w4a8    "$DM/r04_int4_from_int8.safetensors"
run_arm C_nvfp4   "$DM/r04_nvfp4_from_int8.safetensors" --quant dit=nvfp4
run_arm D_nvfp4a8 "$DM/r04_nvfp4_from_int8.safetensors" --quant dit=nvfp4a8

kill $GPULOG 2>/dev/null
echo "### CHAIN DONE $(date +%H:%M:%S)"
python - <<'EOF'
import re,glob
for f in sorted(glob.glob(r'D:/AI-Design/tela-native/rd/logs/r04_[ABCD]*.log')):
    t=open(f,errors='ignore').read()
    perf=re.search(r'encode_ms=([\d.]+) sample_ms=([\d.]+) decode_ms=([\d.]+).*? s=([\d.]+)',t,re.S)
    ex=re.search(r'render_exit=(\d+) wall_s=(\d+)',t)
    bn=re.search(r'(W4A4|W4A8|NVFP4A8|NVFP4|int8\.[\w.]+)',t)
    print(('|'.join([f.split("r04_")[1][:6], ex and ex.group(1) or '?', ex and ex.group(2) or '?', bn and bn.group(1) or '?'])) + (' | perf=%s'%str(perf.groups()) if perf else ' | NO_PERF'))
EOF
