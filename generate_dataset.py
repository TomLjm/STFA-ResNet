"""
离线生成数据集脚本，支持断点续生成与缺块补齐。
"""

import argparse
import math
import os

import numpy as np
from tqdm import tqdm

import config
from dataset import create_sample, expected_split_meta, write_data_manifest


def _ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def _chunk_path(data_dir: str, split: str, chunk_id: int) -> str:
    return os.path.join(data_dir, f"{split}_chunk_{chunk_id:03d}.npz")


def _safe_remove(path: str):
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


def generate_split(
    split: str,
    n_samples: int,
    velocities,
    snr_db: float,
    *,
    resume: bool = False,
    only_missing: bool = False,
) -> dict:
    """
    生成某个数据集划分（train/val/test）
    """
    data_dir = getattr(config, "DATA_DIR", "./data")
    chunk_size = getattr(config, "PRECOMP_CHUNK_SIZE", 50)
    _ensure_dir(data_dir)

    Nt, Nr = config.Nt, config.Nr
    K, T = config.K, config.L_t
    S = Nt * Nr

    n_chunks = math.ceil(n_samples / chunk_size)
    print(f"[{split}] total={n_samples}, chunk_size={chunk_size}, chunks={n_chunks}")

    generated = 0
    skipped = 0
    for chunk_id in range(n_chunks):
        out_path = _chunk_path(data_dir, split, chunk_id)
        idx = chunk_id * chunk_size
        m = min(chunk_size, n_samples - idx)

        if resume and os.path.exists(out_path):
            try:
                with np.load(out_path, mmap_mode="r") as data:
                    ok = (
                        data["x"].shape == (m, T, K, S, 2)
                        and data["y"].shape == (m, T, K, Nr, Nt, 2)
                    )
                    _ = data["x"][0] if m > 0 else None
                    _ = data["y"][0] if m > 0 else None
                if ok:
                    skipped += 1
                    if only_missing:
                        continue
            except Exception:
                _safe_remove(out_path)
                print(f"[{split}] removed corrupted chunk: {out_path}")

        print(f"[{split}] generating chunk {chunk_id+1}/{n_chunks}, samples {idx}~{idx+m-1}")
        x_arr = np.empty((m, T, K, S, 2), dtype=np.float16)
        y_arr = np.empty((m, T, K, Nr, Nt, 2), dtype=np.float16)

        for i in tqdm(range(m), desc=f"{split}-chunk{chunk_id:03d}", leave=False):
            if isinstance(velocities, (list, tuple)):
                v = np.random.uniform(velocities[0], velocities[1])
            else:
                v = float(velocities)

            seed = np.random.randint(0, 2**31 - 1)
            H, H_LS, _, _ = create_sample(
                config.CDL_MODEL,
                Nt,
                Nr,
                K,
                T,
                v,
                snr_db,
                config.PILOT_INTERVAL,
                seed,
            )
            H_LS_flat = H_LS.reshape(T, K, S)
            x = np.stack([np.real(H_LS_flat), np.imag(H_LS_flat)], axis=-1)
            y = np.stack([np.real(H), np.imag(H)], axis=-1)
            x_arr[i] = x.astype(np.float16)
            y_arr[i] = y.astype(np.float16)

        np.savez_compressed(out_path, x=x_arr, y=y_arr)
        generated += 1
        print(f"[{split}] saved chunk to {out_path}")

    return {"generated_chunks": generated, "skipped_chunks": skipped, "expected_chunks": n_chunks}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true", help="已存在且合法的 chunk 直接跳过")
    parser.add_argument("--only-missing", action="store_true", help="仅补齐缺失/损坏 chunk")
    parser.add_argument("--manifest", action="store_true", help="生成 data_manifest.json")
    args = parser.parse_args()

    report = {}
    report["train"] = generate_split(
        "train",
        config.N_TRAIN,
        velocities=(config.VEL_MIN, config.VEL_MAX),
        snr_db=config.SNR_TRAIN,
        resume=args.resume,
        only_missing=args.only_missing,
    )
    report["val"] = generate_split(
        "val",
        config.N_VAL,
        velocities=(config.VEL_TEST_NMSE, config.VEL_TEST_NMSE),
        snr_db=config.SNR_TRAIN,
        resume=args.resume,
        only_missing=args.only_missing,
    )
    report["test"] = generate_split(
        "test",
        config.N_TEST,
        velocities=(config.VEL_TEST_NMSE, config.VEL_TEST_NMSE),
        snr_db=config.SNR_TRAIN,
        resume=args.resume,
        only_missing=args.only_missing,
    )

    if args.manifest:
        manifest_path = write_data_manifest({"generate": report, "expected": expected_split_meta()})
        print(f"Saved data manifest: {manifest_path}")
    print("All splits generated.")


if __name__ == "__main__":
    main()

