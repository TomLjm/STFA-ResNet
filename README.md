# STFA-ResNet

**STFA-ResNet: Joint Spatiotemporal-Frequency Channel Estimation for High-Mobility MIMO-OFDM Systems**

本仓库用于复现论文实验（训练、对比评测、消融汇总、曲线 CSV 导出）。

## 1. 环境安装

```bash
pip install -r requirements.txt
```

或：

```bash
conda env create -f environment.yml
conda activate stfa-resnet
```

## 2. 复现档位与论文对应

通过 `STFA_PROFILE` 控制规模：

- `small`：功能冒烟
- `repro`（默认）：单卡友好复现实验流程
- `full`：论文完整规模（`Nt=64, Nr=16, K=256, train/val/test=15000/2000/2000`）

```bash
export STFA_PROFILE=repro
export USE_AMP=1
export ACCUM_STEPS=2
export USE_WANDB=0
```

> 说明：默认关闭 WandB，避免无账号/离线环境复现失败；如需记录可设 `USE_WANDB=1`。

## 3. 一键脚本（可选）

```bash
bash scripts/reproduce_all.sh
```

该脚本会自动：

1. 校验并清理坏数据
2. 补齐缺失数据块
3. 训练 `stfa/sfcnn/deepmimo` 三个模型（分别保存独立权重）
4. 输出 benchmark 汇总
5. 导出逐点 NMSE 曲线 CSV

默认权重路径：

- `checkpoints/stfa_best.pt`
- `checkpoints/sfcnn_best.pt`
- `checkpoints/deepmimo_best.pt`

## 4. 分步复现命令（推荐）

### 4.1 数据生成与校验

```bash
python check_and_remove_bad_chunks.py --remove-bad --manifest
python generate_dataset.py --resume --only-missing --manifest
```

输出在 `data/`，包含 `data/data_manifest.json`。

### 4.2 训练（务必使用独立 checkpoint）

```bash
CKPT_PATH=checkpoints/stfa_best.pt python main.py --mode train --model-name stfa
CKPT_PATH=checkpoints/sfcnn_best.pt python main.py --mode train --model-name sfcnn
CKPT_PATH=checkpoints/deepmimo_best.pt python main.py --mode train --model-name deepmimo
```

### 4.3 评测与基线

```bash
python main.py --mode eval --model-name stfa --model checkpoints/stfa_best.pt
python main.py --mode eval_velocity --model-name stfa --model checkpoints/stfa_best.pt
python main.py --mode baseline --baseline-type ls
python main.py --mode baseline --baseline-type mmse
```

### 4.4 统一 benchmark 与曲线导出

```bash
python scripts/run_benchmarks.py \
  --stfa-ckpt checkpoints/stfa_best.pt \
  --sfcnn-ckpt checkpoints/sfcnn_best.pt \
  --deepmimo-ckpt checkpoints/deepmimo_best.pt

python scripts/export_nmse_curves.py \
  --stfa-ckpt checkpoints/stfa_best.pt \
  --sfcnn-ckpt checkpoints/sfcnn_best.pt \
  --deepmimo-ckpt checkpoints/deepmimo_best.pt
```

> 注意：`run_benchmarks.py` 与 `export_nmse_curves.py` 现在会强校验三模型 checkpoint，缺失会直接报错，避免“未训练模型被误评测”。

### 4.5 BER 曲线导出（对应论文 BER 图）

```bash
python scripts/export_ber_curves.py \
  --stfa-ckpt checkpoints/stfa_best.pt \
  --sfcnn-ckpt checkpoints/sfcnn_best.pt \
  --deepmimo-ckpt checkpoints/deepmimo_best.pt \
  --n-samples 50 \
  --output results/ber_vs_snr.csv
```

### 4.6 跨信道泛化表导出（对应论文 Table I）

先分别训练两份 STFA 权重：

```bash
# 训练设置一：CDL-C only
export CDL_MODEL=CDL-C
CKPT_PATH=checkpoints/stfa_cdlc_only.pt python main.py --mode train --model-name stfa

# 训练设置二：Mixed(A+C+D)
export CDL_MODEL=MIXED
CKPT_PATH=checkpoints/stfa_mixed_acd.pt python main.py --mode train --model-name stfa
```

导出泛化表：

```bash
python scripts/export_cross_model_generalization.py \
  --model-name stfa \
  --single-ckpt checkpoints/stfa_cdlc_only.pt \
  --mixed-ckpt checkpoints/stfa_mixed_acd.pt \
  --n-samples 100 \
  --repeats 5 \
  --output results/cross_model_generalization.csv
```

### 4.7 消融实验

```bash
bash run_ablation_background.sh
python summarize_ablation.py
```

## 5. 结果文件说明

- `results/benchmark_summary.csv`：统一对比表
- `results/nmse_vs_snr.csv`：SNR 曲线原始数据
- `results/nmse_vs_velocity.csv`：速度曲线原始数据
- `results/ber_vs_snr.csv`：BER 曲线原始数据
- `results/cross_model_generalization.csv`：跨信道泛化表（Table I 风格）
- `ablation_summary.md` / `ablation_summary.csv`：消融汇总
- `data/data_manifest.json`：预生成数据完整性信息

## 6. 外部 baseline（Channelformer）接入

本仓库不内置 Channelformer 实现，采用外部评测结果接入方式。

```bash
python scripts/run_benchmarks.py \
  --stfa-ckpt checkpoints/stfa_best.pt \
  --sfcnn-ckpt checkpoints/sfcnn_best.pt \
  --deepmimo-ckpt checkpoints/deepmimo_best.pt \
  --channelformer-csv results/channelformer_eval.csv
```

CSV 列要求：

`model,nmse_db_at_train_snr,params_m,inference_sec_100samples,source`，且需包含 `model=channelformer` 的行。

## 7. 复现实用说明

- 若显存不足：优先 `STFA_PROFILE=repro`，再调小 `BATCH_SIZE` 或增大 `ACCUM_STEPS`
- 若数据校验失败：先 `check_and_remove_bad_chunks.py --remove-bad`，再 `generate_dataset.py --resume --only-missing`
- 若追求论文主结果，请使用 `STFA_PROFILE=full` 并报告硬件与训练时长

## 8. 引用

见 `CITATION.cff`。
