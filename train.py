"""
STFA-ResNet 训练脚本
"""

import contextlib
import os
import random
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
import config
from dataset import ChannelDataset, PrecomputedChannelDataset
from models import STFAResNetV2, SF_CNN, DeepMIMO_Net

try:
    import wandb
    _HAS_WANDB = True
except ImportError:
    _HAS_WANDB = False


def _to_complex(x: torch.Tensor) -> torch.Tensor:
    if x.shape[-1] == 2:
        return torch.complex(x[..., 0], x[..., 1])
    return x


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_model(model_name: str, T: int, K: int, S: int, Nr: int, Nt: int) -> nn.Module:
    model_name = model_name.lower()
    if model_name == "stfa":
        hidden = getattr(config, "MODEL_HIDDEN", 32 if not config.SMALL_MODE else 64)
        lstm_hidden = getattr(config, "MODEL_LSTM_HIDDEN", 128)
        lstm_pool = getattr(config, "MODEL_LSTM_POOL", (8, 8))
        lightweight = getattr(config, "MODEL_LIGHTWEIGHT", False)
        ablation = os.getenv("ABLATION_MODE", getattr(config, "MODEL_ABLATION", "full")).strip().lower()
        if ablation not in ("only_3dcnn", "3dcnn_bilstm", "full"):
            raise ValueError(f"Unsupported ABLATION_MODE='{ablation}'")
        use_lstm = ablation in ("3dcnn_bilstm", "full")
        use_se = ablation == "full"
        model = STFAResNetV2(
            T,
            K,
            S,
            Nr,
            Nt,
            hidden=hidden,
            lstm_hidden=lstm_hidden,
            lstm_pool=lstm_pool,
            lightweight=lightweight,
            use_lstm=use_lstm,
            use_se=use_se,
        )
        meta = {
            "ablation": ablation,
            "hidden": hidden,
            "lstm_hidden": lstm_hidden,
            "lstm_pool": lstm_pool,
            "lightweight": lightweight,
        }
        return model, meta
    if model_name == "sfcnn":
        return SF_CNN(T, K, S, Nr, Nt, hidden=getattr(config, "MODEL_HIDDEN", 48)), {}
    if model_name == "deepmimo":
        return DeepMIMO_Net(T, K, S, Nr, Nt, hidden=getattr(config, "MODEL_HIDDEN", 48)), {}
    raise ValueError(f"Unsupported model_name={model_name}")


def physics_loss(pred, target, lambda_smooth=0.01, use_smooth=True):
    """
    复合损失: L = L_MSE + lambda * L_smooth
    L_smooth: 时域和频域一阶差分
    pred: [B,T,K,Nr,Nt,2] 实部/虚部
    """
    pred_r, pred_i = pred[..., 0], pred[..., 1]
    target_r, target_i = target.real, target.imag
    
    mse = F.mse_loss(pred_r, target_r) + F.mse_loss(pred_i, target_i)
    if not use_smooth:
        return mse

    # 平滑正则: ||D_t H||^2 + ||D_f H||^2
    dt_pred_r = pred_r[:, 1:] - pred_r[:, :-1]
    dt_pred_i = pred_i[:, 1:] - pred_i[:, :-1]
    df_pred_r = pred_r[:, :, 1:] - pred_r[:, :, :-1]
    df_pred_i = pred_i[:, :, 1:] - pred_i[:, :, :-1]
    
    smooth = (dt_pred_r.pow(2).mean() + dt_pred_i.pow(2).mean() +
              df_pred_r.pow(2).mean() + df_pred_i.pow(2).mean())
    
    return mse + lambda_smooth * smooth


def nmse_db(pred, target):
    """NMSE in dB: 10*log10(E[||H_hat - H||^2] / E[||H||^2])"""
    pred_c = torch.complex(pred[..., 0], pred[..., 1]) if pred.shape[-1] == 2 else pred
    target_c = torch.complex(target[..., 0], target[..., 1]) if target.shape[-1] == 2 else target
    
    mse = torch.mean(torch.abs(pred_c - target_c) ** 2)
    power = torch.mean(torch.abs(target_c) ** 2)
    nmse = mse / (power + 1e-10)
    return 10 * torch.log10(nmse + 1e-10)


def train_epoch(
    model,
    loader,
    optimizer,
    device,
    scaler=None,
    lambda_smooth=0.01,
    accum_steps=1,
    use_amp=False,
    use_smooth=True,
):
    model.train()
    total_loss = 0
    step_idx = 0
    optimizer.zero_grad(set_to_none=True)
    amp_ctx = torch.cuda.amp.autocast if use_amp else contextlib.nullcontext
    for x, y in tqdm(loader, desc='Train', leave=False):
        step_idx += 1
        x, y = x.to(device), y.to(device)
        with amp_ctx():
            pred = model(x)
            y_c = _to_complex(y)
            loss = physics_loss(pred, y_c, lambda_smooth, use_smooth=use_smooth)
            loss_for_step = loss / max(1, accum_steps)

        if scaler is not None and use_amp:
            scaler.scale(loss_for_step).backward()
        else:
            loss_for_step.backward()
        if step_idx % max(1, accum_steps) == 0:
            if scaler is not None and use_amp:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        total_loss += loss.item()

    if step_idx % max(1, accum_steps) != 0:
        if scaler is not None and use_amp:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return total_loss / len(loader)


def evaluate(model, loader, device):
    model.eval()
    nmse_list = []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred = model(x)
            nmse = nmse_db(pred, y)
            nmse_list.append(nmse.item())
    return np.mean(nmse_list)


def main(model_name="stfa"):
    set_seed(getattr(config, "SEED", 42))
    start_ts = time.time()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    accum_steps = max(1, int(getattr(config, "ACCUM_STEPS", 1)))
    batch_size = config.BATCH_SIZE * max(1, num_gpus)
    effective_batch = batch_size * accum_steps
    
    T, K, S = config.L_t, config.K, config.Nr * config.Nt
    Nr, Nt = config.Nr, config.Nt
    model, model_meta = build_model(model_name, T, K, S, Nr, Nt)
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model={model_name}, profile={config.PROFILE}, params={n_params/1e6:.3f}M, meta={model_meta}")
    if num_gpus > 1:
        model = nn.DataParallel(model)
        print(f'Using DataParallel on {num_gpus} GPUs, total batch_size={batch_size}, effective_batch={effective_batch}')
    
    use_precomp = getattr(config, "USE_PRECOMPUTED_DATA", False)
    if use_precomp:
        print("Loading precomputed train data (scanning ~300 chunks, may take 2-5 min)...", flush=True)
        train_dataset = PrecomputedChannelDataset("train", strict=getattr(config, "DATA_STRICT_CHECK", True))
        print("Loading precomputed val data...", flush=True)
        val_dataset = PrecomputedChannelDataset("val", strict=getattr(config, "DATA_STRICT_CHECK", True))
        print(f"Using PRECOMPUTED data: train={len(train_dataset)}, val={len(val_dataset)}", flush=True)
    else:
        print("Using ONLINE data generation (slower)")
        train_dataset = ChannelDataset(
            config.N_TRAIN, config.CDL_MODEL,
            (config.VEL_MIN, config.VEL_MAX), config.SNR_TRAIN
        )
        val_dataset = ChannelDataset(
            config.N_VAL, config.CDL_MODEL,
            (config.VEL_TEST_NMSE,) * 2, config.SNR_TRAIN, seed=123
        )
    
    num_workers = getattr(config, 'NUM_WORKERS', 0)
    train_loader = DataLoader(train_dataset, batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size, shuffle=False, num_workers=0)
    
    optimizer = optim.Adam(model.parameters(), lr=config.LR_INIT)
    scheduler = optim.lr_scheduler.StepLR(optimizer, config.LR_DECAY_EPOCH, config.LR_DECAY)
    use_amp = bool(getattr(config, "USE_AMP", True) and torch.cuda.is_available())
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    
    n_batches = len(train_loader)
    print(
        f"Start training: {config.EPOCHS} epochs, {n_batches} batches/epoch, "
        f"batch_size={batch_size}, accum_steps={accum_steps}, effective_batch={effective_batch}, amp={use_amp}"
    )
    if torch.cuda.is_available():
        total_mem_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"Device metadata: gpus={num_gpus}, gpu0_total_mem_gb={total_mem_gb:.2f}, seed={config.SEED}")
    
    use_wandb = getattr(config, 'USE_WANDB', False) and _HAS_WANDB
    if use_wandb:
        wandb.init(
            project=getattr(config, 'WANDB_PROJECT', 'STFA-ResNet'),
            name=getattr(config, 'WANDB_RUN_NAME', None),
            config={
                'epochs': config.EPOCHS,
                'batch_size': batch_size,
                'effective_batch': effective_batch,
                'lr': config.LR_INIT,
                'Nt': config.Nt, 'Nr': config.Nr, 'K': config.K,
                'CDL_MODEL': config.CDL_MODEL,
                'LAMBDA_SMOOTH': config.LAMBDA_SMOOTH,
                'profile': config.PROFILE,
                'amp': use_amp,
                'accum_steps': accum_steps,
                'model_name': model_name,
                'model_params_m': n_params / 1e6,
                **{f"model_meta/{k}": str(v) for k, v in model_meta.items()},
            },
        )
    
    default_ckpt_map = {
        "stfa": getattr(config, "MODEL_CKPT_PATH_STFA", "checkpoints/stfa_best.pt"),
        "sfcnn": getattr(config, "MODEL_CKPT_PATH_SFCNN", "checkpoints/sfcnn_best.pt"),
        "deepmimo": getattr(config, "MODEL_CKPT_PATH_DEEPMIMO", "checkpoints/deepmimo_best.pt"),
    }
    default_ckpt = default_ckpt_map.get(model_name.lower(), getattr(config, "MODEL_CKPT_PATH", "checkpoints/stfa_best.pt"))
    ckpt_path = os.getenv("CKPT_PATH", default_ckpt)
    ckpt_dir = os.path.dirname(ckpt_path)
    if ckpt_dir:
        os.makedirs(ckpt_dir, exist_ok=True)
    best_nmse = float('inf')
    try:
        for epoch in range(config.EPOCHS):
            loss = train_epoch(
                model,
                train_loader,
                optimizer,
                device,
                scaler=scaler,
                lambda_smooth=config.LAMBDA_SMOOTH,
                accum_steps=accum_steps,
                use_amp=use_amp,
                use_smooth=model_name == "stfa",
            )
            nmse = evaluate(model, val_loader, device)
            scheduler.step()
            lr_now = scheduler.get_last_lr()[0]

            if nmse < best_nmse:
                best_nmse = nmse
                state = model.module.state_dict() if num_gpus > 1 else model.state_dict()
                torch.save(state, ckpt_path)

            print(f'Epoch {epoch+1}/{config.EPOCHS} Loss={loss:.6f} NMSE={nmse:.2f} dB (best={best_nmse:.2f})')

            if use_wandb:
                wandb.log({
                    'epoch': epoch + 1,
                    'train/loss': loss,
                    'val/nmse_db': nmse,
                    'best_nmse_db': best_nmse,
                    'lr': lr_now,
                })
    except torch.cuda.OutOfMemoryError:
        if getattr(config, "OOM_RETRY_HINT", True):
            print(
                "OOM detected. 建议依次尝试: "
                "1) STFA_PROFILE=small 或 repro; "
                "2) 减小 BATCH_SIZE; "
                "3) 增大 ACCUM_STEPS; "
                "4) USE_AMP=1; "
                "5) 选择更轻量模型配置。"
            )
        raise
    
    if use_wandb:
        wandb.finish()
    elapsed = time.time() - start_ts
    print(f'Done. Best NMSE: {best_nmse:.2f} dB, elapsed={elapsed/60:.1f} min')


if __name__ == '__main__':
    main()
