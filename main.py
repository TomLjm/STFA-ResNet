#!/usr/bin/env python3
"""
STFA-ResNet 论文复现 - 主程序
运行训练和评估
"""

import argparse
import os
import numpy as np
import torch
import config
from train import main as train_main
from dataset import ChannelDataset, create_sample
from models import STFAResNetV2, SF_CNN, DeepMIMO_Net
from mimo_ofdm import mmse_channel_estimation_simplified


def evaluate_nmse(model, n_samples=200, cdl_model='CDL-C', snr_db=10, velocity=120, device='cpu'):
    """评估 NMSE (dB)"""
    from torch.utils.data import DataLoader
    dataset = ChannelDataset(n_samples, cdl_model, (velocity, velocity), snr_db, seed=999)
    loader = DataLoader(dataset, 32, shuffle=False)
    
    model.eval()
    nmse_list = []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred = model(x)
            if pred.shape[-1] == 2:
                pred_c = torch.complex(pred[..., 0], pred[..., 1])
            else:
                pred_c = pred
            y_c = torch.complex(y[..., 0], y[..., 1])
            mse = torch.mean(torch.abs(pred_c - y_c) ** 2)
            power = torch.mean(torch.abs(y_c) ** 2)
            nmse = 10 * torch.log10(mse / power + 1e-10)
            nmse_list.append(nmse.item())
    return np.mean(nmse_list)


def evaluate_classic_baselines(n_samples=100, snr_db=10, use_mmse=False):
    """评估 LS/MMSE baseline 的 NMSE"""
    Nt, Nr = config.Nt, config.Nr
    K, T = config.K, config.L_t
    pilot_interval = max(config.PILOT_INTERVAL, Nt)
    
    nmse = []
    for i in range(n_samples):
        H, H_LS, X, pilot_idx = create_sample(
            config.CDL_MODEL, Nt, Nr, K, T, 120, snr_db, pilot_interval, i
        )
        H_est = mmse_channel_estimation_simplified(H_LS, snr_db) if use_mmse else H_LS
        mse = np.mean(np.abs(H_est - H)**2)
        power = np.mean(np.abs(H)**2)
        nmse.append(10 * np.log10(mse / power + 1e-10))
    return np.mean(nmse)


def _build_dl_model(model_name: str):
    model_name = model_name.lower()
    if model_name == "stfa":
        m = STFAResNetV2(config.L_t, config.K, config.Nr * config.Nt, config.Nr, config.Nt)
    elif model_name == "sfcnn":
        m = SF_CNN(config.L_t, config.K, config.Nr * config.Nt, config.Nr, config.Nt)
    elif model_name == "deepmimo":
        m = DeepMIMO_Net(config.L_t, config.K, config.Nr * config.Nt, config.Nr, config.Nt)
    else:
        raise ValueError(f"Unsupported model {model_name}")
    return m


def run_nmse_vs_snr(model_name="stfa", model_path=None, device='cuda'):
    """NMSE vs SNR 曲线 (论文 Fig. 3)"""
    print("Evaluating NMSE vs SNR...")
    model = _build_dl_model(model_name)
    if model_path and __import__('os').path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    
    results = []
    for snr in range(0, 21, 2):
        nmse = evaluate_nmse(model, 100, config.CDL_MODEL, snr, config.VEL_TEST_NMSE, device)
        results.append((snr, nmse))
        print(f"  SNR={snr} dB: NMSE={nmse:.2f} dB")
    return results


def run_nmse_vs_velocity(model_name="stfa", model_path=None, device='cuda', snr_db=10):
    print("Evaluating NMSE vs velocity...")
    model = _build_dl_model(model_name)
    if model_path and os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    results = []
    for v in range(30, 351, 20):
        nmse = evaluate_nmse(model, 100, config.CDL_MODEL, snr_db, v, device)
        results.append((v, nmse))
        print(f"  velocity={v} km/h: NMSE={nmse:.2f} dB")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['train', 'eval', 'baseline', 'eval_velocity'], default='train')
    parser.add_argument('--model-name', choices=['stfa', 'sfcnn', 'deepmimo', 'channelformer'], default='stfa')
    parser.add_argument('--small', action='store_true', help='使用小规模配置快速测试')
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--model', type=str, default=None, help='checkpoint 路径；不传则按 model-name 使用默认路径')
    parser.add_argument('--baseline-type', choices=['ls', 'mmse'], default='ls')
    parser.add_argument('--external-model', type=str, default=None, help='外部 baseline checkpoint（目前用于 Channelformer）')
    args = parser.parse_args()
    
    if args.small:
        import config
        config.SMALL_MODE = True
        config.Nt = 8
        config.Nr = 4
        config.K = 64
        config.L_t = 8
        config.N_TRAIN = 500
        config.N_VAL = 100
        config.N_TEST = 100
        config.EPOCHS = 10
        config.BATCH_SIZE = 16
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    default_ckpt_map = {
        "stfa": getattr(config, "MODEL_CKPT_PATH_STFA", "checkpoints/stfa_best.pt"),
        "sfcnn": getattr(config, "MODEL_CKPT_PATH_SFCNN", "checkpoints/sfcnn_best.pt"),
        "deepmimo": getattr(config, "MODEL_CKPT_PATH_DEEPMIMO", "checkpoints/deepmimo_best.pt"),
    }
    model_ckpt = args.model or default_ckpt_map.get(args.model_name)
    
    if args.mode == 'train':
        if args.epochs:
            config.EPOCHS = args.epochs
        if args.model_name == "channelformer":
            if not args.external_model or not os.path.exists(args.external_model):
                raise FileNotFoundError("Channelformer 需要通过 --external-model 提供 checkpoint")
            print("Channelformer 由外部实现提供，当前入口仅支持评测。")
            return
        train_main(model_name=args.model_name)
    elif args.mode == 'eval':
        if args.model_name == "channelformer":
            if not args.external_model or not os.path.exists(args.external_model):
                raise FileNotFoundError("Channelformer 评测需要 --external-model 指定 checkpoint")
            print("Channelformer 需通过外部实现评测脚本接入；当前主入口不直接实例化该模型。")
            return
        run_nmse_vs_snr(args.model_name, model_ckpt, device)
    elif args.mode == 'eval_velocity':
        if args.model_name == "channelformer":
            if not args.external_model or not os.path.exists(args.external_model):
                raise FileNotFoundError("Channelformer 评测需要 --external-model 指定 checkpoint")
            print("Channelformer 需通过外部实现评测脚本接入；当前主入口不直接实例化该模型。")
            return
        run_nmse_vs_velocity(args.model_name, model_ckpt, device, snr_db=config.SNR_TRAIN)
    elif args.mode == 'baseline':
        use_mmse = args.baseline_type == "mmse"
        nmse = evaluate_classic_baselines(100, config.SNR_TRAIN, use_mmse=use_mmse)
        print(f"{args.baseline_type.upper()} Baseline NMSE @ {config.SNR_TRAIN}dB: {nmse:.2f} dB")


if __name__ == '__main__':
    main()
