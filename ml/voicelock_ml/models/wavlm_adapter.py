"""Pretrained WavLM-Large foundation feature adapter with learned layer-mix and optional LoRA."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class LoRALinear(nn.Module):
    """Low-rank adapter wrapping a frozen nn.Linear layer."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        self.base = base
        for param in self.base.parameters():
            param.requires_grad = False
        self.scale = alpha / float(rank)
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scale


def inject_wavlm_lora(wavlm: nn.Module, rank: int, top_layers: int) -> None:
    """Attach rank-r LoRA to FFN dense projections of the top N WavLM encoder layers."""
    if rank <= 0:
        return
    layers = getattr(wavlm.encoder, "layers", [])
    for layer in layers[-top_layers:]:
        layer.feed_forward.intermediate_dense = LoRALinear(
            layer.feed_forward.intermediate_dense, rank=rank
        )
        layer.feed_forward.output_dense = LoRALinear(
            layer.feed_forward.output_dense, rank=rank
        )


class WavLMAdapter(nn.Module):
    """Extracts layer-weighted WavLM-Large features aligned to STFT time frames."""

    def __init__(
        self,
        out_dim: int,
        model_name: str = "microsoft/wavlm-large",
        freeze: bool = True,
        lora_rank: int = 0,
        lora_top_layers: int = 6,
    ) -> None:
        super().__init__()
        from transformers import WavLMModel

        self.wavlm = WavLMModel.from_pretrained(model_name)
        self.wavlm.config.layerdrop = 0.0
        self.wavlm.config.mask_time_prob = 0.0
        self.wavlm.config.mask_feature_prob = 0.0
        hidden_size = int(self.wavlm.config.hidden_size)
        num_layers = int(self.wavlm.config.num_hidden_layers) + 1

        if freeze:
            for param in self.wavlm.parameters():
                param.requires_grad = False
        if lora_rank > 0:
            inject_wavlm_lora(self.wavlm, rank=lora_rank, top_layers=lora_top_layers)

        self.layer_weights = nn.Parameter(torch.zeros(num_layers))
        self.proj = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, out_dim),
            nn.LayerNorm(out_dim),
        )
        self._frozen = freeze and lora_rank == 0
        if self._frozen:
            self.wavlm.eval()

    def train(self, mode: bool = True) -> WavLMAdapter:
        """Keep frozen WavLM in eval mode without triggering per-forward transformers kernelize()."""
        super().train(mode)
        if self._frozen:
            nn.Module.train(self.wavlm, False)
        return self

    def forward(self, wav: torch.Tensor, target_frames: int) -> torch.Tensor:
        """Return STFT-aligned WavLM features [B, target_frames, out_dim] from [B, L]."""
        if self._frozen:
            with torch.no_grad():
                outputs = self.wavlm(wav, output_hidden_states=True)
        else:
            outputs = self.wavlm(wav, output_hidden_states=True)

        stacked = torch.stack(outputs.hidden_states, dim=0)  # [N_layers, B, T_w, H]
        weights = torch.softmax(self.layer_weights, dim=0).view(-1, 1, 1, 1)
        mixed = (stacked * weights).sum(dim=0)  # [B, T_w, H]
        aligned = F.interpolate(
            mixed.transpose(1, 2),
            size=target_frames,
            mode="linear",
            align_corners=False,
        ).transpose(1, 2)
        return self.proj(aligned)
