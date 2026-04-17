"""
信道估计数据集
生成/加载 CDL 信道、导频、LS 估计
"""

import os
import glob
import json
from datetime import datetime, timezone
import numpy as np
import torch
from torch.utils.data import Dataset
import config
from channel_model import generate_cdl_channel
from mimo_ofdm import (
    generate_pilot_symbols,
    transmit_over_channel,
    ls_channel_estimation,
    snr_to_noise_var,
)


def create_sample(cdl_model, Nt, Nr, K, T, velocity_kmh, snr_db, pilot_interval, seed=None):
    """
    创建单个样本: (H_LS, H_true, X_pilot, pilot_idx)
    """
    if seed is not None:
        np.random.seed(seed)
    
    H = generate_cdl_channel(cdl_model, Nt, Nr, K, T, velocity_kmh, seed)
    X_pilot, pilot_idx = generate_pilot_symbols(Nt, K, pilot_interval, seed)
    
    # 复制导频到所有时间
    X = np.tile(X_pilot[np.newaxis, :, :], (T, 1, 1))
    
    noise_var = snr_to_noise_var(snr_db)
    Y = transmit_over_channel(H, X, noise_var)
    
    H_LS = ls_channel_estimation(Y, X, pilot_idx)
    
    return H, H_LS, X, pilot_idx


def expected_split_meta() -> dict:
    chunk = getattr(config, "PRECOMP_CHUNK_SIZE", 50)
    return {
        "train": {
            "expected_samples": config.N_TRAIN,
            "expected_chunks": config.expected_chunk_count(config.N_TRAIN, chunk),
        },
        "val": {
            "expected_samples": config.N_VAL,
            "expected_chunks": config.expected_chunk_count(config.N_VAL, chunk),
        },
        "test": {
            "expected_samples": config.N_TEST,
            "expected_chunks": config.expected_chunk_count(config.N_TEST, chunk),
        },
    }


def write_data_manifest(report: dict, output_path: str | None = None) -> str:
    path = output_path or getattr(config, "DATA_MANIFEST_PATH", "./data/data_manifest.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "profile": getattr(config, "PROFILE", "unknown"),
        "Nt": config.Nt,
        "Nr": config.Nr,
        "K": config.K,
        "L_t": config.L_t,
        "chunk_size": getattr(config, "PRECOMP_CHUNK_SIZE", 50),
        "expected": expected_split_meta(),
        "report": report,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return path


class ChannelDataset(Dataset):
    """延迟加载信道数据集"""
    def __init__(self, n_samples, cdl_model, velocities, snr_db, seed=42):
        self.n_samples = n_samples
        self.cdl_model = cdl_model
        self.velocities = velocities
        self.snr_db = snr_db
        self.rng = np.random.default_rng(seed)
    
    def __len__(self):
        return self.n_samples
    
    def __getitem__(self, idx):
        v = self.rng.uniform(self.velocities[0], self.velocities[1])
        s = self.rng.integers(0, 2**31)
        cdl_model = self.cdl_model
        if isinstance(cdl_model, str) and cdl_model.upper() == "MIXED":
            cdl_model = self.rng.choice(["CDL-A", "CDL-C", "CDL-D"])
        H, H_LS, _, _ = create_sample(
            cdl_model, config.Nt, config.Nr, config.K, config.L_t,
            v, self.snr_db, config.PILOT_INTERVAL, s
        )
        S = config.Nr * config.Nt
        
        # 输入: 实虚部分离 [T, K, S, 2]
        H_LS_flat = H_LS.reshape(config.L_t, config.K, S)
        x = np.stack([np.real(H_LS_flat), np.imag(H_LS_flat)], axis=-1)
        
        H_flat = H.reshape(config.L_t, config.K, S)
        y = np.stack([np.real(H_flat), np.imag(H_flat)], axis=-1)
        
        # 目标: 复数信道 [T, K, Nr, Nt, 2]
        H_tensor = torch.from_numpy(np.stack([np.real(H), np.imag(H)], axis=-1)).float()
        return torch.from_numpy(x).float(), H_tensor


class PrecomputedChannelDataset(Dataset):
    """
    使用 generate_dataset.py 预生成的数据集

    数据组织:
      DATA_DIR/{split}_chunk_XXX.npz
      其中:
        x: [M, T, K, S, 2] float16
        y: [M, T, K, Nr, Nt, 2] float16
    """

    def __init__(self, split: str, data_dir: str | None = None, dtype=np.float32, strict: bool | None = None):
        self.split = split
        self.data_dir = data_dir or getattr(config, "DATA_DIR", "./data")
        self.dtype = dtype
        self.strict = getattr(config, "DATA_STRICT_CHECK", True) if strict is None else strict

        pattern = os.path.join(self.data_dir, f"{split}_chunk_*.npz")
        files = sorted(glob.glob(pattern))
        if not files:
            raise FileNotFoundError(f"No precomputed data found for split='{split}' in {self.data_dir}")

        expected = expected_split_meta().get(split, {})
        expected_chunks = expected.get("expected_chunks")
        expected_samples = expected.get("expected_samples")

        self._files = []
        self._spans = []  # (start, end)
        self._bad_files = []
        total = 0
        n_files = len(files)
        for i, path in enumerate(files):
            if (i + 1) % 50 == 0 or i == 0:
                print(f"  Scanning chunk {i+1}/{n_files}...", flush=True)
            try:
                with np.load(path, mmap_mode="r") as data:
                    x = data["x"]
                    y = data["y"]
                    if x.shape[0] != y.shape[0]:
                        raise ValueError(f"x/y sample mismatch: {x.shape[0]} vs {y.shape[0]}")
                    _ = x[0] if x.shape[0] > 0 else None
                    _ = y[0] if y.shape[0] > 0 else None
                    n = x.shape[0]
            except Exception as exc:
                self._bad_files.append((path, str(exc)))
                if self.strict:
                    continue
                raise

            self._files.append(path)
            self._spans.append((total, total + n))
            total += n

        self._n_samples = total
        self._cache_path = None
        self._cache_data = None

        errors = []
        if self._bad_files:
            errors.append(f"bad_chunks={len(self._bad_files)}")
        if expected_chunks is not None and len(self._files) != expected_chunks:
            errors.append(f"chunk_count={len(self._files)} expected={expected_chunks}")
        if expected_samples is not None and self._n_samples != expected_samples:
            errors.append(f"samples={self._n_samples} expected={expected_samples}")

        if errors and self.strict:
            fix_hint = (
                "请先执行: python check_and_remove_bad_chunks.py --manifest --remove-bad "
                "&& python generate_dataset.py --resume --only-missing --manifest"
            )
            detail = "; ".join(errors)
            raise RuntimeError(
                f"Precomputed dataset check failed for split='{split}': {detail}. {fix_hint}"
            )

    def __len__(self):
        return self._n_samples

    def _load_file(self, path: str):
        if self._cache_path != path:
            self._cache_data = np.load(path)
            self._cache_path = path

    def __getitem__(self, idx: int):
        if idx < 0:
            idx += self._n_samples
        if idx < 0 or idx >= self._n_samples:
            raise IndexError(idx)

        # 查找对应的文件
        for path, (start, end) in zip(self._files, self._spans):
            if start <= idx < end:
                local_idx = idx - start
                self._load_file(path)
                x = self._cache_data["x"][local_idx].astype(self.dtype)
                y = self._cache_data["y"][local_idx].astype(self.dtype)
                return torch.from_numpy(x), torch.from_numpy(y)

        # 理论上不会到这里
        raise IndexError(idx)

