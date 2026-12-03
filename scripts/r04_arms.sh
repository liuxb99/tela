#!/usr/bin/env bash
# R04 量化四臂對拍（dense 基線：spark off、step-cache off 預設、固定 prompt/seed/knots/size/frames）
# 於 D:/AI-Design/tela-native/native/build/sm120 執行
set -e
cd "$(dirname "$0")/../native/build/sm120"
MODELS="D:/Comfy-Desktop/ComfyUI-Shared/models"
LOGDIR=../../../rd/logs
OUTDIR=../../../rd/out
PROMPT="a white dove taking flight over a calm lake at sunrise, cinematic"
# 正式規格：1344x768、124 幀、6 步、seed 釘選、spark off（dense 基線）
COMMON="--models \"$MODELS\" --frames 124 --size 1344x768 --steps 6 --seed 42 --audio none --spark off --prompt \"$PROMPT\""

arm() { # $1=arm名 $2=checkpoint檔名
  echo "== ARM $1 ckpt=$2 $(date -Is) =="
  local t0=$(date +%s)
  ./h3.exe render $COMMON --checkpoint "$2" -o "$OUTDIR/r04_$1.mp4" > "$LOGDIR/r04_$1.log" 2>&1
  local rc=$?
  echo "render_exit=$rc wall=$(( $(date +%s) - t0 ))s" >> "$LOGDIR/r04_$1.log"
  grep "tela:perf" "$LOGDIR/r04_$1.log" | tail -1 || true
  grep -i "resident\|streamed" "$LOGDIR/r04_$1.log" | tail -2 || true
}

arm A_int8     minimax_h3_ref2va_pruned_int8_convrot.safetensors
arm B_w4a8     r04_int4_from_int8.safetensors
arm C_nvfp4    r04_nvfp4_from_int8.safetensors
arm D_nvfp4a8  r04_nvfp4_from_int8.safetensors   # 同檔，--quant 決定路由

# D 臂需顯式 quant 路由（nvfp4 ckpt 默認走 base W4A16）：
# 實際執行時 D 用：$COMMON --checkpoint r04_nvfp4_from_int8.safetensors --quant dit=nvfp4a8
# （本腳本為骨架，正式四臂命令由 LEDGER 記錄實際展開版）
