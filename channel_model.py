"""
3GPP TR 38.901 风格的 CDL 信道模型
生成高移动性 MIMO-OFDM 时变信道
"""

import numpy as np
from scipy import signal
import config


def velocity_to_doppler(velocity_kmh, fc_hz=config.fc, c=3e8):
    """速度(km/h)转换为最大多普勒频移(Hz)"""
    v_ms = velocity_kmh / 3.6
    fd = v_ms * fc_hz / c
    return fd


def generate_cdl_channel(cdl_model, Nt, Nr, K, T, velocity_kmh, seed=None):
    """
    生成 CDL 风格的双选择性 MIMO-OFDM 信道
    
    基于 3GPP TR 38.901 的简化实现:
    - 多径簇结构
    - 多普勒扩展
    - 空间相关性
    
    Args:
        cdl_model: 'CDL-A', 'CDL-C', 或 'CDL-D'
        Nt, Nr: 发射/接收天线数
        K: 子载波数
        T: OFDM符号数(时间维度)
        velocity_kmh: 移动速度 km/h
        seed: 随机种子
    
    Returns:
        H: 复数信道 [T, K, Nr, Nt]
    """
    if seed is not None:
        np.random.seed(seed)
    
    params = config.CDL_PARAMS.get(cdl_model, config.CDL_PARAMS['CDL-C'])
    rms_delay_ns = params['rms_delay_ns']
    num_clusters = params['num_clusters']
    k_factor_db = params['k_factor_db']
    los = params['los']
    
    fd = velocity_to_doppler(velocity_kmh)  # 最大多普勒频移
    Ts = config.T_ofdm  # OFDM符号周期
    
    # 生成簇延迟 (指数功率延迟分布)
    tau_cluster = np.sort(np.random.exponential(rms_delay_ns * 1e-9, num_clusters))
    tau_cluster = tau_cluster - tau_cluster[0]
    
    # 簇功率 (指数衰减)
    powers = np.exp(-tau_cluster / (rms_delay_ns * 1e-9))
    if los and k_factor_db > -100:
        k_linear = 10 ** (k_factor_db / 10)
        powers = powers / (1 + k_linear)
        powers[0] = k_linear * powers[0]  # LOS分量
    powers = powers / np.sum(powers)
    
    # 频率响应: H[k] = sum_l p_l * exp(-j2pi*k*delta_f*tau_l)
    delta_f = config.delta_f
    k_idx = np.arange(K)
    H_freq_clusters = np.zeros((num_clusters, K), dtype=complex)
    for l in range(num_clusters):
        H_freq_clusters[l] = np.sqrt(powers[l]) * np.exp(-1j * 2 * np.pi * k_idx * delta_f * tau_cluster[l])
    
    # 时变: Jakes 模型 - 每个径的时变复增益
    n_oscillators = 16
    theta_n = 2 * np.pi * np.arange(n_oscillators) / n_oscillators
    t_idx = np.arange(T) * Ts
    doppler_phase = 2 * np.pi * fd * np.outer(t_idx, np.cos(theta_n))
    jakes_gain_all = np.sum(np.exp(1j * doppler_phase), axis=1) / np.sqrt(n_oscillators)  # [T]
    
    H = np.zeros((T, K, Nr, Nt), dtype=complex)
    
    for l in range(num_clusters):
        # 空间矩阵 - 每簇独立的随机 MIMO 增益
        spatial = np.sqrt(powers[l]) * (np.random.randn(Nr, Nt) + 1j * np.random.randn(Nr, Nt))
        
        # H[t,k] += jakes[t] * H_freq[l,k] * spatial
        for t in range(T):
            for k in range(K):
                H[t, k] += jakes_gain_all[t] * H_freq_clusters[l, k] * spatial
    
    # 归一化使 E[||H||^2_F] 合理
    power = np.mean(np.abs(H)**2)
    H = H / np.sqrt(power) * np.sqrt(Nt * Nr)
    
    return H


def generate_channel_batch(cdl_model, Nt, Nr, K, T, velocities, batch_size, seed=None):
    """
    批量生成信道样本
    
    Returns:
        H_batch: [batch_size, T, K, Nr, Nt]
    """
    H_batch = np.zeros((batch_size, T, K, Nr, Nt), dtype=complex)
    
    for i in range(batch_size):
        v = np.random.uniform(velocities[0], velocities[1]) if isinstance(velocities, (list, tuple)) else velocities
        seed_i = seed + i if seed is not None else None
        H_batch[i] = generate_cdl_channel(cdl_model, Nt, Nr, K, T, v, seed_i)
    
    return H_batch
