"""
MIMO-OFDM 系统: 导频传输、LS/MMSE 信道估计
"""

import numpy as np
import config


def generate_pilot_symbols(Nt, K, pilot_interval, seed=None):
    """
    正交导频: 每 pilot_interval 子载波一块，块内子载波 block*interval+nt 仅天线 nt 发送
    """
    if seed is not None:
        np.random.seed(seed)
    pilot_interval = max(pilot_interval, Nt)
    pilot_idx = []
    X_pilot = np.zeros((K, Nt), dtype=complex)
    for block in range((K + pilot_interval - 1) // pilot_interval):
        for nt in range(min(Nt, pilot_interval)):
            k = block * pilot_interval + nt
            if k < K:
                pilot_idx.append(k)
                s = (np.random.randint(0, 2) * 2 - 1) + 1j * (np.random.randint(0, 2) * 2 - 1)
                X_pilot[k, nt] = s / np.sqrt(2)
    return X_pilot, np.array(pilot_idx) if pilot_idx else np.array([0])


def ls_channel_estimation(Y, X, pilot_idx):
    """
    正交导频: 子载波 k=block*interval+nt 仅天线 nt 发送
    H_LS[nr,nt] at k = Y[nr]/X[nt]
    每个 (nr,nt) 在 k in {nt, interval+nt, 2*interval+nt, ...} 有估计，线性插值
    """
    T, K, Nr = Y.shape
    Nt = X.shape[2]
    pilot_interval = max(8, Nt)
    H_LS = np.zeros((T, K, Nr, Nt), dtype=complex)
    
    for t in range(T):
        for i, k in enumerate(pilot_idx):
            if k >= K:
                continue
            X_k = X[t, k]
            Y_k = Y[t, k]
            for nt in range(Nt):
                if np.abs(X_k[nt]) > 1e-10:
                    H_LS[t, k, :, nt] = Y_k / (X_k[nt] + 1e-12)
        
        for nr in range(Nr):
            for nt in range(Nt):
                # 对 (nr,nt)，导频在 k = 0*interval+nt, 1*interval+nt, ...
                ki = np.arange(nt, K, pilot_interval)
                if len(ki) == 0:
                    ki = np.array([0])
                hp = H_LS[t, ki, nr, nt]
                if len(ki) < 2:
                    H_LS[t, :, nr, nt] = hp[0]
                else:
                    H_LS[t, :, nr, nt] = (np.interp(np.arange(K), ki, np.real(hp)) +
                        1j * np.interp(np.arange(K), ki, np.imag(hp)))
    
    return H_LS


def transmit_over_channel(H, X, noise_var, rng=None):
    """
    Y[k,t] = H[k,t] @ X[k,t] + N[k,t]
    
    Args:
        H: [T, K, Nr, Nt]
        X: [T, K, Nt]
        noise_var: 噪声方差 (每维)
    """
    if rng is None:
        rng = np.random
    Y = np.einsum('tkij,tkj->tki', H, X) + np.sqrt(noise_var/2) * (rng.randn(*H.shape[:3]) + 1j * rng.randn(*H.shape[:3]))
    return Y


def snr_to_noise_var(snr_db, Es=1.0):
    """SNR(dB) -> 噪声方差 (实部或虚部)"""
    snr_linear = 10 ** (snr_db / 10)
    return Es / snr_linear


def mmse_channel_estimation_simplified(H_LS, snr_db):
    """
    简化 MMSE: 标量维纳滤波 H_MMSE = alpha * H_LS
    alpha = sigma_h^2 / (sigma_h^2 + sigma_n^2)
    """
    snr_linear = 10 ** (snr_db / 10)
    alpha = snr_linear / (1 + snr_linear)
    return alpha * H_LS
