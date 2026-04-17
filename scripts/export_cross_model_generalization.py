#!/usr/bin/env python3
"""导出跨信道泛化表（Table I 风格）CSV。"""

import argparse
import csv
import os

import numpy as np
import torch

import config
from dataset import create_sample
from main import _build_dl_model


def _load_model(model_name: str, ckpt: str, device: str):
    if not ckpt:
        raise ValueError(f"{model_name} 缺少 checkpoint 路径，请显式传入。")
    if not os.path.exists(ckpt):
        raise FileNotFoundError(f"{model_name} checkpoint not found: {ckpt}")
    model = _build_dl_model(model_name).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()
    return model


def _pred_to_complex(pred: torch.Tensor) -> torch.Tensor:
    if pred.shape[-1] == 2:
        return torch.complex(pred[..., 0], pred[..., 1])
    return pred


def _eval_nmse_one_run(
    model: torch.nn.Module,
    cdl_model: str,
    n_samples: int,
    snr_db: float,
    velocity_kmh: float,
    seed: int,
    device: str,
) -> float:
    nmse_list = []
    with torch.no_grad():
        for i in range(n_samples):
            h_true, h_ls, _, _ = create_sample(
                cdl_model,
                config.Nt,
                config.Nr,
                config.K,
                config.L_t,
                velocity_kmh,
                snr_db,
                config.PILOT_INTERVAL,
                seed + i,
            )
            t, k, nr, nt = h_ls.shape
            s = nr * nt
            x = np.stack([np.real(h_ls.reshape(t, k, s)), np.imag(h_ls.reshape(t, k, s))], axis=-1).astype(np.float32)
            xt = torch.from_numpy(x).unsqueeze(0).to(device)
            yt = torch.from_numpy(h_true).unsqueeze(0).to(device)

            pred = model(xt)
            pred_c = _pred_to_complex(pred)
            mse = torch.mean(torch.abs(pred_c - yt) ** 2)
            power = torch.mean(torch.abs(yt) ** 2)
            nmse_db = 10.0 * torch.log10(mse / (power + 1e-10) + 1e-10)
            nmse_list.append(float(nmse_db.item()))
    return float(np.mean(nmse_list))


def _eval_setting(
    setting_name: str,
    model: torch.nn.Module,
    cdl_models: list[str],
    repeats: int,
    n_samples: int,
    snr_db: float,
    velocity_kmh: float,
    seed: int,
    device: str,
):
    rows = []
    per_cdl_means = []
    for cdl in cdl_models:
        run_vals = []
        for r in range(repeats):
            val = _eval_nmse_one_run(
                model=model,
                cdl_model=cdl,
                n_samples=n_samples,
                snr_db=snr_db,
                velocity_kmh=velocity_kmh,
                seed=seed + r * 10000,
                device=device,
            )
            run_vals.append(val)
        mean_v = float(np.mean(run_vals))
        std_v = float(np.std(run_vals))
        per_cdl_means.append(mean_v)
        rows.append(
            {
                "training_setting": setting_name,
                "test_cdl": cdl,
                "nmse_db_mean": mean_v,
                "nmse_db_std": std_v,
            }
        )

    avg = float(np.mean(per_cdl_means))
    rows.append(
        {
            "training_setting": setting_name,
            "test_cdl": "AVG",
            "nmse_db_mean": avg,
            "nmse_db_std": 0.0,
        }
    )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="results/cross_model_generalization.csv")
    parser.add_argument("--model-name", choices=["stfa", "sfcnn", "deepmimo"], default="stfa")
    parser.add_argument("--single-ckpt", required=True, help="CDL-C only 训练得到的 checkpoint")
    parser.add_argument("--mixed-ckpt", required=True, help="Mixed(A+C+D) 训练得到的 checkpoint")
    parser.add_argument("--n-samples", type=int, default=100, help="每次评测样本数")
    parser.add_argument("--repeats", type=int, default=5, help="重复次数，用于统计 mean±std")
    parser.add_argument("--snr-db", type=float, default=10.0)
    parser.add_argument("--velocity-kmh", type=float, default=120.0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--cdl-models", default="CDL-A,CDL-C,CDL-D")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cdl_models = [x.strip() for x in args.cdl_models.split(",") if x.strip()]
    if not cdl_models:
        raise ValueError("cdl-models 不能为空")

    single_model = _load_model(args.model_name, args.single_ckpt, device)
    mixed_model = _load_model(args.model_name, args.mixed_ckpt, device)

    rows = []
    rows.extend(
        _eval_setting(
            setting_name="CDL-C only",
            model=single_model,
            cdl_models=cdl_models,
            repeats=args.repeats,
            n_samples=args.n_samples,
            snr_db=args.snr_db,
            velocity_kmh=args.velocity_kmh,
            seed=args.seed,
            device=device,
        )
    )
    rows.extend(
        _eval_setting(
            setting_name="Mixed (A+C+D)",
            model=mixed_model,
            cdl_models=cdl_models,
            repeats=args.repeats,
            n_samples=args.n_samples,
            snr_db=args.snr_db,
            velocity_kmh=args.velocity_kmh,
            seed=args.seed + 500000,
            device=device,
        )
    )

    with open(args.output, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "model",
                "training_setting",
                "test_cdl",
                "snr_db",
                "velocity_kmh",
                "nmse_db_mean",
                "nmse_db_std",
                "n_samples",
                "repeats",
            ]
        )
        for r in rows:
            w.writerow(
                [
                    args.model_name,
                    r["training_setting"],
                    r["test_cdl"],
                    args.snr_db,
                    args.velocity_kmh,
                    f'{r["nmse_db_mean"]:.4f}',
                    f'{r["nmse_db_std"]:.4f}',
                    args.n_samples,
                    args.repeats,
                ]
            )

    print(f"Saved cross-model generalization CSV: {args.output}")


if __name__ == "__main__":
    main()
