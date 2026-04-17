#!/usr/bin/env python3
"""导出 BER vs SNR 曲线（CSV）。"""

import argparse
import csv
import os

import numpy as np
import torch

import config
from dataset import create_sample
from main import _build_dl_model
from mimo_ofdm import mmse_channel_estimation_simplified, snr_to_noise_var, transmit_over_channel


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


def _estimate_dl(model: torch.nn.Module, h_ls: np.ndarray, device: str) -> np.ndarray:
    t, k, nr, nt = h_ls.shape
    s = nr * nt
    x = np.stack([np.real(h_ls.reshape(t, k, s)), np.imag(h_ls.reshape(t, k, s))], axis=-1).astype(np.float32)
    xt = torch.from_numpy(x).unsqueeze(0).to(device)
    with torch.no_grad():
        pred = model(xt)
        pred_c = _pred_to_complex(pred)[0].detach().cpu().numpy()
    return pred_c


def _qpsk_mod(bits: np.ndarray) -> np.ndarray:
    # bits: [..., 2]
    sym = (2 * bits[..., 0] - 1) + 1j * (2 * bits[..., 1] - 1)
    return sym / np.sqrt(2.0)


def _qpsk_demod(symbols: np.ndarray) -> np.ndarray:
    b0 = (np.real(symbols) > 0).astype(np.int8)
    b1 = (np.imag(symbols) > 0).astype(np.int8)
    return np.stack([b0, b1], axis=-1)


def _zf_detect(y: np.ndarray, h_est: np.ndarray) -> np.ndarray:
    # y: [T,K,Nr], h_est: [T,K,Nr,Nt] -> x_hat: [T,K,Nt]
    t, k, _, nt = h_est.shape
    x_hat = np.zeros((t, k, nt), dtype=np.complex64)
    for ti in range(t):
        for ki in range(k):
            h = h_est[ti, ki]  # [Nr,Nt]
            yh = y[ti, ki]     # [Nr]
            x_hat[ti, ki] = np.linalg.pinv(h) @ yh
    return x_hat


def _ber_for_estimator(
    estimator_name: str,
    model: torch.nn.Module | None,
    snr_db: int,
    n_samples: int,
    cdl_model: str,
    velocity: float,
    device: str,
    base_seed: int,
) -> float:
    total_bits = 0
    total_err = 0
    nt = config.Nt
    k = config.K
    t = config.L_t
    noise_var = snr_to_noise_var(snr_db)

    for i in range(n_samples):
        seed = base_seed + i
        h_true, h_ls, _, _ = create_sample(
            cdl_model,
            config.Nt,
            config.Nr,
            config.K,
            config.L_t,
            velocity,
            snr_db,
            config.PILOT_INTERVAL,
            seed,
        )

        if estimator_name == "ls":
            h_est = h_ls
        elif estimator_name == "mmse":
            h_est = mmse_channel_estimation_simplified(h_ls, snr_db)
        else:
            if model is None:
                raise ValueError(f"{estimator_name} 模型未加载")
            h_est = _estimate_dl(model, h_ls, device)

        rng = np.random.default_rng(seed + 12345)
        bits = rng.integers(0, 2, size=(t, k, nt, 2), dtype=np.int8)
        x_data = _qpsk_mod(bits)
        y = transmit_over_channel(h_true, x_data, noise_var, rng=rng)
        x_hat = _zf_detect(y, h_est)
        bits_hat = _qpsk_demod(x_hat)

        err = int(np.sum(bits_hat != bits))
        total_err += err
        total_bits += bits.size

    return total_err / max(1, total_bits)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="results/ber_vs_snr.csv")
    parser.add_argument("--stfa-ckpt", default="checkpoints/stfa_best.pt")
    parser.add_argument("--sfcnn-ckpt", default="checkpoints/sfcnn_best.pt")
    parser.add_argument("--deepmimo-ckpt", default="checkpoints/deepmimo_best.pt")
    parser.add_argument("--n-samples", type=int, default=50, help="每个 SNR 的 Monte Carlo 样本数")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--cdl-model", default=config.CDL_MODEL)
    parser.add_argument("--velocity-kmh", type=float, default=config.VEL_TEST_NMSE)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = {
        "stfa": _load_model("stfa", args.stfa_ckpt, device),
        "sfcnn": _load_model("sfcnn", args.sfcnn_ckpt, device),
        "deepmimo": _load_model("deepmimo", args.deepmimo_ckpt, device),
    }

    snr_values = list(range(0, 21, 2))
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "snr_db", "velocity_kmh", "ber", "n_samples", "cdl_model"])
        for snr in snr_values:
            for name in ("ls", "mmse"):
                ber = _ber_for_estimator(
                    name,
                    None,
                    snr,
                    args.n_samples,
                    args.cdl_model,
                    args.velocity_kmh,
                    device,
                    base_seed=args.seed + snr * 1000,
                )
                w.writerow([name, snr, args.velocity_kmh, f"{ber:.8f}", args.n_samples, args.cdl_model])

            for name in ("stfa", "sfcnn", "deepmimo"):
                ber = _ber_for_estimator(
                    name,
                    models[name],
                    snr,
                    args.n_samples,
                    args.cdl_model,
                    args.velocity_kmh,
                    device,
                    base_seed=args.seed + snr * 1000,
                )
                w.writerow([name, snr, args.velocity_kmh, f"{ber:.8f}", args.n_samples, args.cdl_model])

    print(f"Saved BER CSV: {args.output}")


if __name__ == "__main__":
    main()
