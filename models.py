"""STFA-ResNet learned estimator, following Section IV and Fig. 1."""

import torch
from torch import nn


class SEBlock(nn.Module):
    """Use one STF-wide descriptor per feature channel (Eqs. 8–10)."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        bottleneck = max(1, channels // reduction)
        self.gate = nn.Sequential(
            nn.Linear(channels, bottleneck),
            nn.ReLU(),
            nn.Linear(bottleneck, channels),
            nn.Sigmoid(),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        weights = self.gate(features.mean(dim=(2, 3, 4)))
        return features * weights[:, :, None, None, None]


class STFAResNet(nn.Module):
    """Refine an LS window of shape [batch, time, subcarrier, antenna_pair, 2]."""

    def __init__(
        self,
        subcarriers: int,
        antenna_pairs: int,
        channels: int = 8,
        lstm_hidden: int = 8,
    ):
        super().__init__()
        if min(subcarriers, antenna_pairs, channels, lstm_hidden) < 1:
            raise ValueError("Grid and hidden dimensions must be positive")
        self.subcarriers = subcarriers
        self.antenna_pairs = antenna_pairs
        self.encoder = nn.Sequential(
            nn.Conv3d(2, channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv3d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv3d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        # Each time step retains all frequency, antenna-pair and feature entries.
        grid_features = subcarriers * antenna_pairs * channels
        self.temporal = nn.LSTM(
            grid_features, lstm_hidden, batch_first=True, bidirectional=True
        )
        self.restore_grid = nn.Linear(2 * lstm_hidden, grid_features)
        self.attention = SEBlock(channels)
        self.refine = nn.Conv3d(channels, 2, kernel_size=3, padding=1)

    def forward(self, h_ls: torch.Tensor) -> torch.Tensor:
        if h_ls.ndim != 5 or h_ls.shape[2:] != (self.subcarriers, self.antenna_pairs, 2):
            raise ValueError("Expected [B, T, configured K, configured S, 2] for the LS window")

        encoded = self.encoder(h_ls.permute(0, 4, 1, 2, 3))
        batch, channels, time, freq, space = encoded.shape
        sequence = encoded.permute(0, 2, 3, 4, 1).flatten(start_dim=2)
        context, _ = self.temporal(sequence)
        grid = self.restore_grid(context).reshape(batch, time, freq, space, channels)
        weighted = self.attention(grid.permute(0, 4, 1, 2, 3))
        delta = self.refine(weighted).permute(0, 2, 3, 4, 1)
        return h_ls + delta
