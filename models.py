import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import config


class DSConv3d(nn.Module):
    """Depthwise-Separable 3D conv for lower FLOPs."""
    def __init__(self, in_ch, out_ch, kernel_size=3, padding=1):
        super().__init__()
        self.dw = nn.Conv3d(in_ch, in_ch, kernel_size=kernel_size, padding=padding, groups=in_ch, bias=False)
        self.pw = nn.Conv3d(in_ch, out_ch, kernel_size=1, bias=False)

    def forward(self, x):
        return self.pw(self.dw(x))


class SEBlock(nn.Module):
    """Squeeze-and-Excitation 通道注意力"""
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(channels, max(channels // reduction, 8)),
            nn.ReLU(inplace=True),
            nn.Linear(max(channels // reduction, 8), channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x: [B, C, T, K, S] -> squeeze to [B, C]
        b, c = x.shape[0], x.shape[1]
        y = x.mean(dim=[2, 3, 4])  # [B, C]
        y = self.fc(y).view(b, c, 1, 1, 1)
        return x * y


class STFAResNet(nn.Module):
    """
    STFA-ResNet: 时空频注意力残差网络
    1. 3D Conv 联合 STF 特征
    2. BiLSTM 时域建模
    3. SE 通道注意力
    4. 残差精炼
    """
    def __init__(self, T, K, S, cin=2, hidden=64, lstm_hidden=128, se_reduction=8):
        super().__init__()
        self.T, self.K, self.S = T, K, S
        self.S_flat = S  # Nr*Nt
        F_dim = K * S * hidden  # BiLSTM 输入维度
        
        # 3D Conv: 输入 [B, 2, T, K, S]
        self.conv3d_1 = nn.Conv3d(cin, hidden, kernel_size=(2, 3, 3), padding=(0, 1, 1))
        self.conv3d_2 = nn.Conv3d(hidden, hidden, kernel_size=(2, 3, 3), padding=(0, 1, 1))
        self.bn1 = nn.BatchNorm3d(hidden)
        self.bn2 = nn.BatchNorm3d(hidden)
        
        # BiLSTM: 对 T 维做序列建模
        self.lstm = nn.LSTM(F_dim, lstm_hidden, batch_first=True, bidirectional=True)
        self.lstm_proj = nn.Linear(lstm_hidden * 2, hidden)
        
        # SE Attention
        self.se = SEBlock(hidden, reduction=se_reduction)
        
        # 残差精炼头: 预测 Delta_H
        self.refine = nn.Sequential(
            nn.Conv3d(hidden, hidden, 3, padding=1),
            nn.ReLU(),
            nn.Conv3d(hidden, 2, 3, padding=1)  # 输出实部虚部
        )

    def forward(self, x):
        """
        x: [B, T, K, S, 2] 实虚部分离的 LS 信道估计
        输出: [B, T, K, Nr, Nt] 复数信道
        """
        B = x.shape[0]
        # [B, T, K, S, 2] -> [B, 2, T, K, S]
        x = x.permute(0, 4, 1, 2, 3)
        
        # 3D Conv
        h = F.relu(self.bn1(self.conv3d_1(x)))
        h = F.relu(self.bn2(self.conv3d_2(h)))
        # h: [B, C, T', K, S], T' = T - 2
        T_prime = h.shape[2]
        
        # BiLSTM: 对 T 维度做序列
        # [B, C, T', K, S] -> [B, T', C*K*S]
        h_flat = h.permute(0, 2, 1, 3, 4).reshape(B, T_prime, -1)
        h_lstm, _ = self.lstm(h_flat)
        h_lstm = self.lstm_proj(h_lstm)  # [B, T', hidden]
        h_lstm = h_lstm.permute(0, 2, 1).unsqueeze(-1).unsqueeze(-1)
        h_lstm = h_lstm.expand(-1, -1, T_prime, self.K, self.S)
        # 与 h 对齐: h 是 [B,C,T',K,S], 需要把 lstm 输出融合
        # 简化: 将 lstm 输出 reshape 成 [B, C, T', K, S]
        h_combined = h + h_lstm[:, :h.shape[1], :, :, :]
        
        # SE
        h_att = self.se(h_combined)
        
        # Refine: 预测 Delta_H
        delta = self.refine(h_att)  # [B, 2, T', K, S]
        
        # 残差: H_hat = H_init + Delta_H
        # 需要对 T 做 padding 对齐
        x_init = x[:, :, 1:T_prime+1] if T_prime + 1 <= x.shape[2] else F.pad(x, (0,0,0,0,0,1))[:, :, :T_prime]
        if x_init.shape[1] == 1:
            x_init = x[:, :, :T_prime]
        h_hat = x_init + delta
        
        # [B, 2, T, K, S] -> [B, T, K, S] 复数
        h_complex = torch.complex(h_hat[:, 0], h_hat[:, 1])
        
        # [B, T, K, S] -> [B, T, K, Nr, Nt]
        Nr = int(np.sqrt(self.S))
        Nt = self.S // Nr
        h_complex = h_complex.reshape(B, T_prime, self.K, Nr, Nt)
        
        return h_complex


class STFAResNetV2(nn.Module):
    """
    修正版 STFA-ResNet: 使用 padding 保持 T 不变
    LSTM 前用 pooling 降维，避免 K*S*hidden 导致 LSTM 权重 32GB OOM
    """
    def __init__(
        self,
        T,
        K,
        S,
        Nr,
        Nt,
        cin=2,
        hidden=64,
        lstm_hidden=128,
        lstm_pool=(8, 8),
        se_reduction=8,
        lightweight=False,
        use_lstm=True,
        use_se=True,
    ):
        super().__init__()
        self.T, self.K, self.S, self.Nr, self.Nt = T, K, S, Nr, Nt
        self.lstm_pool = lstm_pool
        self.lightweight = lightweight
        self.use_lstm = use_lstm
        self.use_se = use_se
        
        # 3D Conv with padding 保持 T 不变
        conv3d = DSConv3d if lightweight else nn.Conv3d
        self.conv3d_1 = conv3d(cin, hidden, kernel_size=3, padding=1)
        self.conv3d_2 = conv3d(hidden, hidden, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm3d(hidden)
        self.bn2 = nn.BatchNorm3d(hidden)
        
        # LSTM 前 pooling 降维: [B,C,T,K,S] -> [B,C,T,Kp,Sp], 避免 LSTM 输入 16M 维
        Kp, Sp = lstm_pool
        lstm_in_dim = hidden * Kp * Sp
        self.pool3d = nn.AdaptiveAvgPool3d((T, Kp, Sp))
        self.lstm = nn.LSTM(lstm_in_dim, lstm_hidden, batch_first=True, bidirectional=True)
        self.lstm_fc = nn.Linear(lstm_hidden * 2, hidden)
        
        self.se = SEBlock(hidden, reduction=se_reduction)
        self.refine = nn.Sequential(
            conv3d(hidden, hidden, 3, padding=1),
            nn.ReLU(),
            conv3d(hidden, 2, 3, padding=1)
        )

    def forward(self, x):
        B = x.shape[0]
        x_in = x.permute(0, 4, 1, 2, 3)  # [B,2,T,K,S]
        
        h = F.relu(self.bn1(self.conv3d_1(x_in)))
        h = F.relu(self.bn2(self.conv3d_2(h)))
        Tp, Kp, Sp = h.shape[2], h.shape[3], h.shape[4]
        
        # Pooling 降维后 BiLSTM (避免 LSTM 输入 16M 维 OOM)
        if self.use_lstm:
            h_pool = self.pool3d(h)  # [B,C,T,Kp,Sp]
            h_seq = h_pool.permute(0, 2, 1, 3, 4).reshape(B, Tp, -1)
            h_lstm, _ = self.lstm(h_seq)
            h_lstm = self.lstm_fc(h_lstm).permute(0, 2, 1).unsqueeze(3).unsqueeze(4)
            h_lstm = h_lstm.expand(-1, -1, Tp, Kp, Sp)
            h = h + h_lstm
        
        if self.use_se:
            h = self.se(h)
        delta = self.refine(h)
        
        # 残差: H_hat = H_LS + Delta
        h_out = x_in + delta
        
        h_c = torch.complex(h_out[:, 0], h_out[:, 1])
        h_c = h_c.reshape(B, Tp, self.K, self.Nr, self.Nt)
        # 返回 [B,T,K,Nr,Nt,2] 以兼容 DataParallel（gather 时复数张量可能变 float）
        return torch.stack([h_c.real, h_c.imag], dim=-1)


class SF_CNN(nn.Module):
    """SF-CNN: 空间-频 CNN，无显式时域建模 (论文 baseline)"""
    def __init__(self, T, K, S, Nr, Nt, hidden=64):
        super().__init__()
        self.T, self.K, self.S, self.Nr, self.Nt = T, K, S, Nr, Nt
        self.conv1 = nn.Conv2d(2, hidden, 3, padding=1)
        self.conv2 = nn.Conv2d(hidden, hidden, 3, padding=1)
        self.conv3 = nn.Conv2d(hidden, 2, 3, padding=1)

    def forward(self, x):
        # x: [B, T, K, S, 2] - 对每个 t 独立处理
        B, T, K, S, _ = x.shape
        x = x.permute(0, 1, 4, 2, 3).reshape(B * T, 2, K, S)
        h = F.relu(self.conv1(x))
        h = F.relu(self.conv2(h))
        h = self.conv3(h)
        h = h.reshape(B, T, 2, K, S).permute(0, 1, 3, 4, 2)
        h_c = torch.complex(h[..., 0], h[..., 1]).reshape(B, T, K, self.Nr, self.Nt)
        return h_c


class DeepMIMO_Net(nn.Module):
    """DeepMIMO-Net: 2D CNN on spatial-frequency (论文 baseline)"""
    def __init__(self, T, K, S, Nr, Nt, hidden=64):
        super().__init__()
        self.Nr, self.Nt = Nr, Nt
        self.conv1 = nn.Conv2d(2, hidden, 5, padding=2)
        self.conv2 = nn.Conv2d(hidden, hidden, 5, padding=2)
        self.conv3 = nn.Conv2d(hidden, 2, 5, padding=2)

    def forward(self, x):
        B, T, K, S, _ = x.shape
        x = x.reshape(B * T, 2, K, S)
        h = F.relu(self.conv1(x))
        h = F.relu(self.conv2(h))
        h = self.conv3(h)
        h = h.reshape(B, T, 2, K, S)
        h_c = torch.complex(h[..., 0], h[..., 1]).reshape(B, T, K, self.Nr, self.Nt)
        return h_c
