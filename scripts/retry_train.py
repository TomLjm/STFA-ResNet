#!/usr/bin/env python3
"""带自动重试的训练入口，优先用于 ablation 后台任务。"""

import argparse
import os
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="train")
    parser.add_argument("--model-name", default="stfa")
    parser.add_argument("--max-retries", type=int, default=int(os.getenv("MAX_RETRIES", "2")))
    args = parser.parse_args()

    retries = max(0, args.max_retries)
    batch_size = int(os.getenv("BATCH_SIZE", "0")) or None
    accum = int(os.getenv("ACCUM_STEPS", "1"))
    profile = os.getenv("STFA_PROFILE", "repro")

    for attempt in range(retries + 1):
        env = os.environ.copy()
        if batch_size is not None:
            env["BATCH_SIZE"] = str(batch_size)
        cmd = [sys.executable, "main.py", "--mode", args.mode, "--model-name", args.model_name]
        print(f"[retry_train] attempt={attempt+1}/{retries+1}, profile={profile}, accum={accum}, batch={batch_size}")
        code = subprocess.call(cmd, env=env)
        if code == 0:
            print("[retry_train] success")
            return 0
        if attempt < retries:
            if batch_size is not None and batch_size > 1:
                batch_size = max(1, batch_size // 2)
            else:
                accum = max(1, accum * 2)
                os.environ["ACCUM_STEPS"] = str(accum)
            print(f"[retry_train] failed (code={code}), retrying with batch={batch_size}, accum={accum}")
        else:
            print(f"[retry_train] failed after retries, code={code}")
            return code
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
