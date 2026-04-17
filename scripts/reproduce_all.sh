#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."

export STFA_PROFILE="${STFA_PROFILE:-repro}"
export USE_AMP="${USE_AMP:-1}"
export ACCUM_STEPS="${ACCUM_STEPS:-2}"
export USE_WANDB="${USE_WANDB:-0}"

mkdir -p checkpoints results

echo "[1/7] 校验并清理坏数据"
python check_and_remove_bad_chunks.py --remove-bad --manifest

echo "[2/7] 补齐缺失数据"
python generate_dataset.py --resume --only-missing --manifest

echo "[3/7] 训练 STFA"
CKPT_PATH="checkpoints/stfa_best.pt" python main.py --mode train --model-name stfa

echo "[4/7] 训练 SF-CNN"
CKPT_PATH="checkpoints/sfcnn_best.pt" python main.py --mode train --model-name sfcnn

echo "[5/7] 训练 DeepMIMO-Net"
CKPT_PATH="checkpoints/deepmimo_best.pt" python main.py --mode train --model-name deepmimo

echo "[6/7] 生成 benchmark 汇总"
python scripts/run_benchmarks.py \
  --stfa-ckpt "checkpoints/stfa_best.pt" \
  --sfcnn-ckpt "checkpoints/sfcnn_best.pt" \
  --deepmimo-ckpt "checkpoints/deepmimo_best.pt"

echo "[7/7] 导出逐点 NMSE 曲线 CSV（不画图）"
python scripts/export_nmse_curves.py \
  --stfa-ckpt "checkpoints/stfa_best.pt" \
  --sfcnn-ckpt "checkpoints/sfcnn_best.pt" \
  --deepmimo-ckpt "checkpoints/deepmimo_best.pt"

echo "Done."
