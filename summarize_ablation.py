#!/usr/bin/env python3
"""
汇总三组消融实验（only_3dcnn / 3dcnn_bilstm / full）的:
- 最佳 NMSE（从训练日志解析）
- 参数量（按当前 config 实例化模型统计）
- FLOPs（按模型结构解析估算，口径 1 MAC = 2 FLOPs）

输出:
1) 终端打印 Markdown 表格
2) 保存到 ablation_summary.md 与 ablation_summary.csv
"""

import csv
import glob
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import config
from models import STFAResNetV2


ABLATIONS = ["only_3dcnn", "3dcnn_bilstm", "full"]


@dataclass
class AblationResult:
    ablation: str
    log_path: str
    best_nmse_db: Optional[float]
    best_epoch: Optional[int]
    params_m: float
    flops_g: float
    status: str
    error_hint: str


def _latest_log(pattern: str) -> str:
    files = glob.glob(pattern)
    if not files:
        return ""
    files.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return files[0]


def _parse_best_nmse(log_path: str) -> Tuple[Optional[float], Optional[int]]:
    if not log_path or not os.path.exists(log_path):
        return None, None
    best_nmse = None
    best_epoch = None
    # 典型行: Epoch 87/100 Loss=24.712277 NMSE=-16.28 dB (best=-16.28)
    pat = re.compile(r"Epoch\s+(\d+)/\d+\s+Loss=.*?NMSE=([\-0-9.]+)\s*dB")
    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = pat.search(line)
            if not m:
                continue
            ep = int(m.group(1))
            nmse = float(m.group(2))
            if best_nmse is None or nmse < best_nmse:
                best_nmse = nmse
                best_epoch = ep
    return best_nmse, best_epoch


def _detect_status(log_path: str) -> Tuple[str, str]:
    if not log_path or not os.path.exists(log_path):
        return "missing_log", "no log"
    text = open(log_path, "r", encoding="utf-8", errors="ignore").read()
    if "OutOfMemoryError" in text or "CUDA out of memory" in text:
        return "failed", "oom"
    if "Traceback" in text:
        return "failed", "exception"
    if "Done. Best NMSE" in text:
        return "completed", ""
    if "Epoch " in text:
        return "interrupted", "incomplete"
    return "unknown", ""


def _module_params_m(use_lstm: bool, use_se: bool) -> float:
    T, K = config.L_t, config.K
    Nr, Nt = config.Nr, config.Nt
    S = Nr * Nt
    m = STFAResNetV2(
        T,
        K,
        S,
        Nr,
        Nt,
        hidden=config.MODEL_HIDDEN,
        lstm_hidden=config.MODEL_LSTM_HIDDEN,
        lstm_pool=config.MODEL_LSTM_POOL,
        lightweight=config.MODEL_LIGHTWEIGHT,
        use_lstm=use_lstm,
        use_se=use_se,
    )
    # 按“参与该消融分支的模块”统计有效参数量
    prefixes = ["conv3d_1", "conv3d_2", "bn1", "bn2", "refine"]  # only 3D-CNN 基础部分
    if use_lstm:
        prefixes += ["lstm", "lstm_fc"]
    if use_se:
        prefixes += ["se"]

    n = 0
    for name, p in m.named_parameters():
        if any(name.startswith(pre) for pre in prefixes):
            n += p.numel()
    return n / 1e6


def _conv3d_flops(in_ch: int, out_ch: int, t: int, k: int, s: int, lightweight: bool) -> int:
    # 口径: 1 MAC = 2 FLOPs
    if lightweight:
        # DSConv3d: depthwise 3x3x3 + pointwise 1x1x1
        kv = 27
        flops_dw = in_ch * t * k * s * kv * 2
        flops_pw = out_ch * t * k * s * in_ch * 2
        return flops_dw + flops_pw
    # 标准 Conv3d 3x3x3
    kv = 27
    return out_ch * t * k * s * in_ch * kv * 2


def _estimate_flops_g(use_lstm: bool, use_se: bool) -> float:
    # 与当前 STFAResNetV2 结构一致的解析估算（前向，batch=1）
    t, k_dim = config.L_t, config.K
    nr, nt = config.Nr, config.Nt
    s_dim = nr * nt
    h = config.MODEL_HIDDEN
    lh = config.MODEL_LSTM_HIDDEN
    kp, sp = config.MODEL_LSTM_POOL
    lightweight = config.MODEL_LIGHTWEIGHT

    total = 0
    # 主干 2 层 + refine 2 层
    total += _conv3d_flops(2, h, t, k_dim, s_dim, lightweight)
    total += _conv3d_flops(h, h, t, k_dim, s_dim, lightweight)
    total += _conv3d_flops(h, h, t, k_dim, s_dim, lightweight)
    total += _conv3d_flops(h, 2, t, k_dim, s_dim, lightweight)

    if use_lstm:
        # pooling 粗略计算（聚合运算）
        bins = (k_dim // kp) * (s_dim // sp)
        pool_out = h * t * kp * sp
        total += pool_out * bins
        # BiLSTM
        lstm_in = h * kp * sp
        mac_step_dir = 4 * (lstm_in * lh + lh * lh)
        total += (2 * mac_step_dir) * t * 2
        # lstm_fc
        total += 2 * ((2 * lh) * h) * t

    if use_se:
        c = h
        fc_mid = max(c // 8, 8)
        total += c * (t * k_dim * s_dim)  # global mean
        total += 2 * (c * fc_mid + fc_mid * c)  # 2-layer FC
        total += c * t * k_dim * s_dim  # scale multiply

    # residual add
    total += 2 * t * k_dim * s_dim
    return total / 1e9


def _ablation_flags(name: str) -> Tuple[bool, bool]:
    if name == "only_3dcnn":
        return False, False
    if name == "3dcnn_bilstm":
        return True, False
    if name == "full":
        return True, True
    raise ValueError(f"Unknown ablation: {name}")


def build_results() -> List[AblationResult]:
    results = []
    for ab in ABLATIONS:
        use_lstm, use_se = _ablation_flags(ab)
        log_path = _latest_log(f"ablation_{ab}_*.log")
        best_nmse, best_epoch = _parse_best_nmse(log_path)
        status, hint = _detect_status(log_path)
        params_m = _module_params_m(use_lstm, use_se)
        flops_g = _estimate_flops_g(use_lstm, use_se)
        results.append(
            AblationResult(
                ablation=ab,
                log_path=log_path,
                best_nmse_db=best_nmse,
                best_epoch=best_epoch,
                params_m=params_m,
                flops_g=flops_g,
                status=status,
                error_hint=hint,
            )
        )
    return results


def _fmt_nmse(nmse: Optional[float], ep: Optional[int]) -> str:
    if nmse is None:
        return "N/A"
    if ep is None:
        return f"{nmse:.2f}"
    return f"{nmse:.2f} (ep{ep})"


def write_outputs(rows: List[AblationResult]) -> None:
    md_lines = []
    md_lines.append("| Ablation | Status | Best NMSE (dB) | Params (M) | FLOPs (G) | Log | Hint |")
    md_lines.append("|---|---|---:|---:|---:|---|---|")
    for r in rows:
        log_name = os.path.basename(r.log_path) if r.log_path else "N/A"
        md_lines.append(
            f"| `{r.ablation}` | {r.status} | {_fmt_nmse(r.best_nmse_db, r.best_epoch)} | "
            f"{r.params_m:.6f} | {r.flops_g:.3f} | `{log_name}` | {r.error_hint or '-'} |"
        )
    md_text = "\n".join(md_lines) + "\n"

    with open("ablation_summary.md", "w", encoding="utf-8") as f:
        f.write(md_text)

    with open("ablation_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ablation", "status", "best_nmse_db", "best_epoch", "params_m", "flops_g", "log_path", "error_hint"])
        for r in rows:
            w.writerow([r.ablation, r.status, r.best_nmse_db, r.best_epoch, f"{r.params_m:.6f}", f"{r.flops_g:.6f}", r.log_path, r.error_hint])

    print(md_text)
    print("Saved: ablation_summary.md")
    print("Saved: ablation_summary.csv")


def main():
    rows = build_results()
    write_outputs(rows)


if __name__ == "__main__":
    main()
