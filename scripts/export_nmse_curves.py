#!/usr/bin/env python3
"""导出可复现用逐点 NMSE 曲线（不画图）。"""

import argparse
import csv
import os

import torch

import config
from main import _build_dl_model, evaluate_nmse, evaluate_classic_baselines


def _load_model(model_name: str, ckpt: str | None, device: str):
    if not ckpt:
        raise ValueError(f"{model_name} 缺少 checkpoint 路径，请显式传入。")
    if not os.path.exists(ckpt):
        raise FileNotFoundError(f"{model_name} checkpoint not found: {ckpt}")
    model = _build_dl_model(model_name).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    return model


def export_snr_csv(path: str, stfa_ckpt: str, sfcnn_ckpt: str, deepmimo_ckpt: str):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    models = {
        "stfa": _load_model("stfa", stfa_ckpt, device),
        "sfcnn": _load_model("sfcnn", sfcnn_ckpt, device),
        "deepmimo": _load_model("deepmimo", deepmimo_ckpt, device),
    }
    snr_values = list(range(0, 21, 2))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "snr_db", "velocity_kmh", "nmse_db"])
        for snr in snr_values:
            v = config.VEL_TEST_NMSE
            w.writerow(["ls", snr, v, f"{evaluate_classic_baselines(100, snr, use_mmse=False):.4f}"])
            w.writerow(["mmse", snr, v, f"{evaluate_classic_baselines(100, snr, use_mmse=True):.4f}"])
            for name, model in models.items():
                nmse = evaluate_nmse(model, 100, config.CDL_MODEL, snr, v, device)
                w.writerow([name, snr, v, f"{nmse:.4f}"])


def export_velocity_csv(path: str, stfa_ckpt: str, sfcnn_ckpt: str, deepmimo_ckpt: str):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    models = {
        "stfa": _load_model("stfa", stfa_ckpt, device),
        "sfcnn": _load_model("sfcnn", sfcnn_ckpt, device),
        "deepmimo": _load_model("deepmimo", deepmimo_ckpt, device),
    }
    velocities = list(range(30, 351, 20))
    snr = config.SNR_TRAIN
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "snr_db", "velocity_kmh", "nmse_db"])
        for v in velocities:
            # 经典 baseline 这里沿用与当前代码一致的评估口径（固定速度在函数内为120），
            # 为保证逐点可复现，先仅导出深度模型速度曲线；LS/MMSE 可按需补充严格逐点函数。
            for name, model in models.items():
                nmse = evaluate_nmse(model, 100, config.CDL_MODEL, snr, v, device)
                w.writerow([name, snr, v, f"{nmse:.4f}"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snr-output", default="results/nmse_vs_snr.csv")
    parser.add_argument("--velocity-output", default="results/nmse_vs_velocity.csv")
    parser.add_argument("--stfa-ckpt", default="checkpoints/stfa_best.pt")
    parser.add_argument("--sfcnn-ckpt", default="checkpoints/sfcnn_best.pt")
    parser.add_argument("--deepmimo-ckpt", default="checkpoints/deepmimo_best.pt")
    args = parser.parse_args()

    export_snr_csv(args.snr_output, args.stfa_ckpt, args.sfcnn_ckpt, args.deepmimo_ckpt)
    export_velocity_csv(args.velocity_output, args.stfa_ckpt, args.sfcnn_ckpt, args.deepmimo_ckpt)
    print(f"Saved: {args.snr_output}")
    print(f"Saved: {args.velocity_output}")


if __name__ == "__main__":
    main()
