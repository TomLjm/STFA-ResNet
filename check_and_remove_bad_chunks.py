#!/usr/bin/env python3
"""扫描并校验 train/val/test chunk，可选删除损坏 chunk。"""

import argparse
import glob
import os
import re

import numpy as np

import config
from dataset import expected_split_meta, write_data_manifest


def _parse_chunk_id(path: str) -> int:
    m = re.search(r"_chunk_(\d+)\.npz$", path)
    return int(m.group(1)) if m else -1


def _expected_shapes(split: str):
    chunk_size = config.PRECOMP_CHUNK_SIZE
    expected = expected_split_meta()[split]["expected_samples"]
    n_chunks = config.expected_chunk_count(expected, chunk_size)
    shape_meta = []
    for cid in range(n_chunks):
        m = min(chunk_size, expected - cid * chunk_size)
        shape_meta.append(
            (
                (m, config.L_t, config.K, config.Nr * config.Nt, 2),
                (m, config.L_t, config.K, config.Nr, config.Nt, 2),
            )
        )
    return shape_meta


def check_split(split: str, remove_bad: bool = False) -> dict:
    root = getattr(config, "DATA_DIR", "data")
    paths = sorted(glob.glob(os.path.join(root, f"{split}_chunk_*.npz")))
    exp_meta = expected_split_meta()[split]
    expected_shapes = _expected_shapes(split)

    print(f"[{split}] 扫描 {len(paths)} 个 chunk...")
    good = []
    bad = []
    present_ids = set()

    for i, p in enumerate(paths):
        if (i + 1) % 50 == 0 or i == 0:
            print(f"  {i+1}/{len(paths)}", flush=True)
        chunk_id = _parse_chunk_id(p)
        present_ids.add(chunk_id)
        try:
            with np.load(p, mmap_mode="r") as d:
                x = d["x"]
                y = d["y"]
                _ = x[0] if x.shape[0] > 0 else None
                _ = y[0] if y.shape[0] > 0 else None
                if 0 <= chunk_id < len(expected_shapes):
                    ex_x, ex_y = expected_shapes[chunk_id]
                    if x.shape != ex_x or y.shape != ex_y:
                        raise ValueError(f"shape mismatch: x={x.shape} y={y.shape}, expected x={ex_x} y={ex_y}")
                if str(x.dtype) != "float16" or str(y.dtype) != "float16":
                    raise ValueError(f"dtype mismatch: x={x.dtype}, y={y.dtype}, expected float16")
                good.append(p)
        except Exception as e:
            bad.append((p, str(e)))

    missing = [i for i in range(exp_meta["expected_chunks"]) if i not in present_ids]
    if remove_bad:
        for p, err in bad:
            os.remove(p)
            print(f"  已删除 {os.path.basename(p)}: {err}")

    valid_samples = 0
    for p in good:
        with np.load(p, mmap_mode="r") as d:
            valid_samples += d["x"].shape[0]

    result = {
        "existing_chunks": len(paths),
        "good_chunks": len(good),
        "bad_chunks": len(bad),
        "missing_chunks": missing,
        "expected_chunks": exp_meta["expected_chunks"],
        "valid_samples": valid_samples,
        "expected_samples": exp_meta["expected_samples"],
    }
    print(f"[{split}] {result}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--remove-bad", action="store_true", help="删除校验失败的 chunk")
    parser.add_argument("--manifest", action="store_true", help="输出 data_manifest.json")
    args = parser.parse_args()

    report = {}
    for split in ("train", "val", "test"):
        report[split] = check_split(split, remove_bad=args.remove_bad)

    if args.manifest:
        manifest_path = write_data_manifest({"verify": report})
        print(f"Saved data manifest: {manifest_path}")
