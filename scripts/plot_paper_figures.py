#!/usr/bin/env python3
"""从结果 CSV 生成论文图表。"""

import argparse
import csv
import os

import matplotlib.pyplot as plt


def read_benchmark(path: str):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            if row["nmse_db_at_train_snr"] == "":
                continue
            rows.append((row["model"], float(row["nmse_db_at_train_snr"])))
    return rows


def plot_benchmark(rows, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    names = [x[0] for x in rows]
    vals = [x[1] for x in rows]

    plt.figure(figsize=(8, 4))
    plt.bar(names, vals)
    plt.ylabel("NMSE (dB)")
    plt.title("Benchmark Comparison")
    plt.tight_layout()
    out = os.path.join(output_dir, "fig_benchmark_nmse.png")
    plt.savefig(out, dpi=200)
    print(f"Saved {out}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark-csv", default="results/benchmark_summary.csv")
    parser.add_argument("--output-dir", default="results/figures")
    args = parser.parse_args()
    rows = read_benchmark(args.benchmark_csv)
    if not rows:
        raise RuntimeError("No rows found in benchmark csv")
    plot_benchmark(rows, args.output_dir)


if __name__ == "__main__":
    main()
