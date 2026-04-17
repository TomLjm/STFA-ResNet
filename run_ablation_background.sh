#!/bin/bash
# 一键启动三组消融后台训练
# 用法:
#   ./run_ablation_background.sh
#   GPU_ONLY_3D=0 GPU_BILSTM=2 GPU_FULL=3 ./run_ablation_background.sh

set -euo pipefail
cd "$(dirname "$0")"

GPU_ONLY_3D="${GPU_ONLY_3D:-0}"
GPU_BILSTM="${GPU_BILSTM:-2}"
GPU_FULL="${GPU_FULL:-3}"
STFA_PROFILE="${STFA_PROFILE:-repro}"
ACCUM_STEPS="${ACCUM_STEPS:-2}"
USE_AMP="${USE_AMP:-1}"
MAX_RETRIES="${MAX_RETRIES:-2}"
TS="$(date +%Y%m%d_%H%M%S)"

run_one () {
  local mode="$1"
  local gpu="$2"
  local ckpt="$3"
  local log="$4"
  echo "[START] mode=${mode} gpu=${gpu} log=${log} ckpt=${ckpt} profile=${STFA_PROFILE}"
  ABLATION_MODE="${mode}" \
  CKPT_PATH="${ckpt}" \
  STFA_PROFILE="${STFA_PROFILE}" \
  ACCUM_STEPS="${ACCUM_STEPS}" \
  USE_AMP="${USE_AMP}" \
  MAX_RETRIES="${MAX_RETRIES}" \
  CUDA_VISIBLE_DEVICES="${gpu}" \
  PYTHONUNBUFFERED=1 \
  nohup python -u scripts/retry_train.py --mode train --model-name stfa > "${log}" 2>&1 &
  echo "  PID: $!"
}

run_one "only_3dcnn" "${GPU_ONLY_3D}" "ablation_only_3dcnn_best.pt" "ablation_only_3dcnn_${TS}.log"
run_one "3dcnn_bilstm" "${GPU_BILSTM}" "ablation_3dcnn_bilstm_best.pt" "ablation_3dcnn_bilstm_${TS}.log"
run_one "full" "${GPU_FULL}" "ablation_full_best.pt" "ablation_full_${TS}.log"

echo "已启动三组消融。查看日志示例:"
echo "  tail -f ablation_only_3dcnn_${TS}.log"
