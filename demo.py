"""Run the estimator and its training objective on a small synthetic pilot window."""

import torch

from losses import physics_loss
from models import STFAResNet


def main() -> None:
    torch.manual_seed(7)
    batch, time, subcarriers, nr, nt = 1, 4, 8, 2, 2
    shape = (batch, time, subcarriers, nr, nt)
    channel = torch.randn(shape, dtype=torch.complex64)

    # One orthogonal pilot per transmit antenna at each grid point (Eq. 1).
    pilots = torch.eye(nt, dtype=channel.dtype)
    received = channel @ pilots + 0.1 * torch.randn_like(channel)
    h_ls = received @ pilots.mH
    window = torch.view_as_real(h_ls.flatten(start_dim=3))
    target = torch.view_as_real(channel.flatten(start_dim=3))

    model = STFAResNet(subcarriers=subcarriers, antenna_pairs=nr * nt)
    estimate = model(window)
    loss = physics_loss(estimate, target, lambda_smooth=0.01)
    loss.backward()

    assert estimate.shape == target.shape
    assert torch.isfinite(loss).item()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    print(f"LS input       {tuple(window.shape)}")
    print(f"Channel output {tuple(estimate.shape)}")
    print(f"Example loss   {loss.item():.3f}")
    print("Backward pass completed with finite gradients.")


if __name__ == "__main__":
    main()
