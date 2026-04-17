#!/usr/bin/env python3
"""统一生成 baseline/模型对比结果 CSV。"""

import argparse
import csv
import os
import time

import torch

import config
from main import evaluate_classic_baselines, evaluate_nmse, _build_dl_model


def _eval_dl(model_name: str, ckpt_path: str | None, device: str):
    if not ckpt_path:
        raise ValueError(f"{model_name} 缺少 checkpoint 路径，请显式传入。")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"{model_name} checkpoint not found: {ckpt_path}")
    model = _build_dl_model(model_name).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    t0 = time.time()
    nmse_snr = evaluate_nmse(model, n_samples=100, cdl_model=config.CDL_MODEL, snr_db=config.SNR_TRAIN, velocity=config.VEL_TEST_NMSE, device=device)
    elapsed = time.time() - t0
    n_params = sum(p.numel() for p in model.parameters())
    return nmse_snr, n_params / 1e6, elapsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="results/benchmark_summary.csv")
    parser.add_argument("--stfa-ckpt", default="checkpoints/stfa_best.pt")
    parser.add_argument("--sfcnn-ckpt", default="checkpoints/sfcnn_best.pt")
    parser.add_argument("--deepmimo-ckpt", default="checkpoints/deepmimo_best.pt")
    parser.add_argument("--channelformer-csv", default="", help="可选：Channelformer 统一协议评测结果CSV")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = []

    ls_nmse = evaluate_classic_baselines(n_samples=100, snr_db=config.SNR_TRAIN, use_mmse=False)
    mmse_nmse = evaluate_classic_baselines(n_samples=100, snr_db=config.SNR_TRAIN, use_mmse=True)
    rows.append(["ls", ls_nmse, "", "", "analytic"])
    rows.append(["mmse", mmse_nmse, "", "", "analytic"])

    for name, ckpt in [("stfa", args.stfa_ckpt), ("sfcnn", args.sfcnn_ckpt), ("deepmimo", args.deepmimo_ckpt)]:
        nmse, params_m, sec = _eval_dl(name, ckpt, device)
        rows.append([name, f"{nmse:.4f}", f"{params_m:.6f}", f"{sec:.3f}", ckpt])

    if args.channelformer_csv:
        if not os.path.exists(args.channelformer_csv):
            raise FileNotFoundError(f"Channelformer csv not found: {args.channelformer_csv}")
        with open(args.channelformer_csv, "r", encoding="utf-8") as f:
            r = csv.DictReader(f)
            found = False
            for row in r:
                if row.get("model", "").strip().lower() == "channelformer":
                    rows.append([
                        "channelformer",
                        row.get("nmse_db_at_train_snr", ""),
                        row.get("params_m", ""),
                        row.get("inference_sec_100samples", ""),
                        row.get("source", args.channelformer_csv),
                    ])
                    found = True
                    break
            if not found:
                raise ValueError("Channelformer csv 中未找到 model=channelformer 的记录")

    with open(args.output, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "nmse_db_at_train_snr", "params_m", "inference_sec_100samples", "source"])
        w.writerows(rows)
    print(f"Saved benchmark summary: {args.output}")


if __name__ == "__main__":
    main()
