"""Optional 1-step Conditional Flow-Matching (CFM) spectral refiner for Stage 3 ablation."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class OneStepCFMRefiner(nn.Module):
    """Lightweight 2D ConvNeXt-style velocity field refining Teacher complex STFT in 1 Euler step."""

    def __init__(self, channels: int = 64, num_layers: int = 4) -> None:
        super().__init__()
        # Input: [x_t (2), anchor_spec (2), mix_spec (2)] = 6 channels
        self.stem = nn.Conv2d(6, channels, kernel_size=3, padding=1)
        self.time_mlp = nn.Sequential(
            nn.Linear(1, channels),
            nn.SiLU(),
            nn.Linear(channels, channels),
        )
        self.layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.GroupNorm(8, channels),
                    nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels),
                    nn.Conv2d(channels, channels * 2, kernel_size=1),
                    nn.SiLU(),
                    nn.Conv2d(channels * 2, channels, kernel_size=1),
                )
                for _ in range(num_layers)
            ]
        )
        self.head = nn.Conv2d(channels, 2, kernel_size=3, padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def predict_velocity(
        self,
        x_t: torch.Tensor,
        anchor_spec: torch.Tensor,
        mix_spec: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """Predict flow velocity v_theta(x_t, t | anchor, mix) of shape [B, 2, F, T]."""
        h = self.stem(torch.cat([x_t, anchor_spec, mix_spec], dim=1))
        t_emb = self.time_mlp(t.view(-1, 1)).unsqueeze(-1).unsqueeze(-1)
        h = h + t_emb
        for layer in self.layers:
            h = h + layer(h)
        return self.head(h)

    def training_loss(
        self,
        target_spec: torch.Tensor,
        anchor_spec: torch.Tensor,
        mix_spec: torch.Tensor,
    ) -> torch.Tensor:
        """Rectified-flow velocity-matching loss from anchor_spec (t=0) to target_spec (t=1)."""
        bsz = target_spec.shape[0]
        t = torch.rand(bsz, device=target_spec.device, dtype=target_spec.dtype)
        t_b = t.view(bsz, 1, 1, 1)
        x_t = (1.0 - t_b) * anchor_spec + t_b * target_spec
        true_v = target_spec - anchor_spec
        pred_v = self.predict_velocity(x_t, anchor_spec, mix_spec, t)
        return F.l1_loss(pred_v, true_v) + 0.5 * F.mse_loss(pred_v, true_v)

    def refine_one_step(self, anchor_spec: torch.Tensor, mix_spec: torch.Tensor) -> torch.Tensor:
        """Apply single-step Euler integration from t=0 to t=1 anchored on Stage-2 output."""
        t0 = torch.zeros(anchor_spec.shape[0], device=anchor_spec.device, dtype=anchor_spec.dtype)
        return anchor_spec + self.predict_velocity(anchor_spec, anchor_spec, mix_spec, t0)
