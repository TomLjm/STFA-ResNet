"""Fidelity and time–frequency smoothness from Section IV-C, Eqs. 12–14."""

import torch


def _mean_squared_frobenius(x: torch.Tensor) -> torch.Tensor:
    # The last axis holds real and imaginary parts. Sum both, then average samples.
    return x.square().flatten(start_dim=1).sum(dim=1).mean()


def physics_loss(
    estimate: torch.Tensor, target: torch.Tensor, lambda_smooth: float
) -> torch.Tensor:
    """Both inputs use [B, T, K, S, 2]. Differences act on the estimate."""
    if estimate.shape != target.shape or estimate.ndim != 5 or estimate.shape[-1] != 2:
        raise ValueError("Estimate and target must have matching [B, T, K, S, 2] shapes")
    if lambda_smooth < 0:
        raise ValueError("lambda_smooth must be nonnegative")
    fidelity = _mean_squared_frobenius(estimate - target)
    time_penalty = _mean_squared_frobenius(estimate.diff(dim=1))
    frequency_penalty = _mean_squared_frobenius(estimate.diff(dim=2))
    return fidelity + lambda_smooth * (time_penalty + frequency_penalty)
