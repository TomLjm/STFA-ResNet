#!/bin/bash
# 后台训练脚本（默认用 GPU 0；可改环境变量指定卡）
# 单卡：CUDA_VISIBLE_DEVICES=0 ./run_train_background.sh
# 多卡：CUDA_VISIBLE_DEVICES=0,2,3,4 ./run_train_background.sh

cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export STFA_PROFILE="${STFA_PROFILE:-repro}"
export USE_AMP="${USE_AMP:-1}"
export ACCUM_STEPS="${ACCUM_STEPS:-2}"
export MAX_RETRIES="${MAX_RETRIES:-2}"
LOG=train_$(date +%Y%m%d_%H%M%S).log
echo "Training in background, log: $LOG (GPU: $CUDA_VISIBLE_DEVICES)"
PYTHONUNBUFFERED=1 nohup python -u scripts/retry_train.py --mode train --model-name stfa >> "$LOG" 2>&1 &
echo "PID: $!"
echo "  tail -f $LOG   # 查看进度"
