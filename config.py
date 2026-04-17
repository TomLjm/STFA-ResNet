"""
STFA-ResNet 论文复现配置文件
基于论文中的实验设置
"""

import os

# 复现档位:
# - small: 快速功能验证
# - repro: 单卡显存友好，推荐默认
# - full: 论文完整设置
PROFILE = os.getenv("STFA_PROFILE", "repro").strip().lower()
if PROFILE not in ("small", "repro", "full"):
    raise ValueError(f"Unsupported STFA_PROFILE={PROFILE!r}, expected small/repro/full")

SMALL_MODE = PROFILE == "small"

# MIMO-OFDM 系统参数 (来自论文 Section V)
if PROFILE == "small":
    Nt, Nr, K = 8, 4, 64
elif PROFILE == "repro":
    Nt, Nr, K = 32, 8, 128
else:
    Nt, Nr, K = 64, 16, 256
L_t = 8          # 时间窗口长度 (OFDM符号数)
fc = 3.5e9       # 载波频率 3.5 GHz
B = 20e6         # 带宽 20 MHz
delta_f = 15e3   # 子载波间隔 15 kHz
T_ofdm = 1.0 / delta_f  # OFDM符号周期

# CDL 信道模型类型: 'CDL-A' (低时延扩展NLOS), 'CDL-C' (高时延扩展NLOS), 'CDL-D' (LOS), 'MIXED'
CDL_MODEL = os.getenv("CDL_MODEL", "CDL-C").strip().upper()
if CDL_MODEL not in ("CDL-A", "CDL-C", "CDL-D", "MIXED"):
    raise ValueError(f"Unsupported CDL_MODEL={CDL_MODEL!r}, expected CDL-A/CDL-C/CDL-D/MIXED")

# CDL 参数 (基于 3GPP TR 38.901 典型值)
CDL_PARAMS = {
    'CDL-A': {'rms_delay_ns': 30, 'num_clusters': 12, 'los': False, 'k_factor_db': -100},
    'CDL-C': {'rms_delay_ns': 300, 'num_clusters': 12, 'los': False, 'k_factor_db': -100},
    'CDL-D': {'rms_delay_ns': 110, 'num_clusters': 12, 'los': True, 'k_factor_db': 10},
}

# 数据集大小
if PROFILE == "small":
    N_TRAIN, N_VAL, N_TEST = 2000, 500, 500
elif PROFILE == "repro":
    N_TRAIN, N_VAL, N_TEST = 6000, 1000, 1000
else:
    N_TRAIN, N_VAL, N_TEST = 15000, 2000, 2000

# 训练参数
if PROFILE == "small":
    BATCH_SIZE = 16
    NUM_WORKERS = 2
    EPOCHS = 30
elif PROFILE == "repro":
    BATCH_SIZE = 2
    NUM_WORKERS = 2
    EPOCHS = 60
else:
    BATCH_SIZE = 8
    NUM_WORKERS = 4
    EPOCHS = 100

# 有效 batch = BATCH_SIZE * ACCUM_STEPS * GPU数
ACCUM_STEPS = int(os.getenv("ACCUM_STEPS", "1"))
USE_AMP = os.getenv("USE_AMP", "1").strip() != "0"
SEED = int(os.getenv("SEED", "42"))
OOM_RETRY_HINT = True
BATCH_SIZE = int(os.getenv("BATCH_SIZE", str(BATCH_SIZE)))

LR_INIT = 1e-3
LR_DECAY = 0.1
LR_DECAY_EPOCH = 20
LAMBDA_SMOOTH = 0.01   # 平滑正则化系数 (论文 ablation: lambda=0.01)

# 速度范围 (km/h) - 论文测试 30-350 km/h
VEL_MIN = 30
VEL_MAX = 350
VEL_TRAIN = 120       # 训练时默认速度
VEL_TEST_NMSE = 60    # NMSE vs SNR 测试速度
VEL_TEST_DOPPLER = 120  # NMSE vs velocity 测试速度

# SNR 范围 (dB)
SNR_MIN = 0
SNR_MAX = 20
SNR_TRAIN = 10        # 训练SNR

# 导频模式
PILOT_INTERVAL = 8    # 导频间隔 (每PILOT_INTERVAL个子载波一个导频)

# wandb（开源复现默认关闭，按需 USE_WANDB=1 开启）
USE_WANDB = os.getenv("USE_WANDB", "0").strip() == "1"
WANDB_PROJECT = 'STFA-ResNet'
WANDB_RUN_NAME = None  # None 则自动生成

# 预生成数据集设置
DATA_DIR = "./data"
USE_PRECOMPUTED_DATA = True   # 使用预生成数据
PRECOMP_CHUNK_SIZE = 50       # 每个 npz 里的样本数
DATA_STRICT_CHECK = True
DATA_MANIFEST_PATH = os.path.join(DATA_DIR, "data_manifest.json")

# 模型压缩配置（用于控制 Params/FLOPs）
# 目标：显著低于原版 hidden=64/lstm_hidden=128 的复杂度
MODEL_HIDDEN = 48
MODEL_LSTM_HIDDEN = 48
MODEL_LSTM_POOL = (6, 6)
MODEL_LIGHTWEIGHT = True
# 消融开关:
# - "only_3dcnn": 仅 3D-CNN
# - "3dcnn_bilstm": 3D-CNN + BiLSTM
# - "full": 3D-CNN + BiLSTM + SE
MODEL_ABLATION = "full"
# 默认权重保存路径（可被环境变量 CKPT_PATH 覆盖）
MODEL_CKPT_PATH = "checkpoints/stfa_best.pt"
MODEL_CKPT_PATH_STFA = "checkpoints/stfa_best.pt"
MODEL_CKPT_PATH_SFCNN = "checkpoints/sfcnn_best.pt"
MODEL_CKPT_PATH_DEEPMIMO = "checkpoints/deepmimo_best.pt"


def expected_chunk_count(n_samples: int, chunk_size: int | None = None) -> int:
    """计算理论 chunk 数。"""
    cs = chunk_size or PRECOMP_CHUNK_SIZE
    return (n_samples + cs - 1) // cs