"""Dual output heads: Complex Spectral Isolation + Residual Speech + Speaker Presence."""

from __future__ import annotations

import torch
from torch import nn

from voicelock_ml.models.band_split import BandMerge


class DualSpectralHead(nn.Module):
    """Predicts target isolated complex STFT and auxiliary non-target residual speech STFT."""

    def __init__(self, band_widths: tuple[int, ...], emb_dim: int, n_freq_bins: int = 257) -> None:
        super().__init__()
        self.target_merge = BandMerge(band_widths, emb_dim, n_freq_bins=n_freq_bins)
        self.residual_merge = BandMerge(band_widths, emb_dim, n_freq_bins=n_freq_bins)

    def forward(
        self, band_feat: torch.Tensor, mix_spec_ri: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (isolated_spec_ri, residual_spec_ri), each [B, 2, F, T]."""
        return (
            self.target_merge(band_feat, mix_spec_ri),
            self.residual_merge(band_feat, mix_spec_ri),
        )


class SpeakerPresenceHead(nn.Module):
    """Scores arbitrary candidate Voicebook embeddings against shared T-F encoder features."""

    def __init__(self, emb_dim: int, spk_emb_dim: int, num_heads: int = 4) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = emb_dim // num_heads
        self.time_norm = nn.LayerNorm(emb_dim)
        self.cand_proj = nn.Sequential(
            nn.Linear(spk_emb_dim, emb_dim),
            nn.LayerNorm(emb_dim),
        )
        self.k_proj = nn.Linear(emb_dim, emb_dim)
        self.v_proj = nn.Linear(emb_dim, emb_dim)
        self.classifier = nn.Sequential(
            nn.Linear(emb_dim * 2, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, 1),
        )

    def forward(self, band_feat: torch.Tensor, cand_embs: torch.Tensor) -> torch.Tensor:
        """Compute presence logits [B, C] for candidate embeddings [B, C, D_spk]."""
        bsz, _, time_steps, dim = band_feat.shape
        n_cand = cand_embs.shape[1]

        time_ctx = self.time_norm(band_feat.mean(dim=1))  # [B, T, D]
        q_raw = self.cand_proj(cand_embs)  # [B, C, D]

        q = q_raw.view(bsz, n_cand, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(time_ctx).view(bsz, time_steps, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(time_ctx).view(bsz, time_steps, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim**-0.5)
        weights = torch.softmax(scores, dim=-1)
        pooled = torch.matmul(weights, v).transpose(1, 2).reshape(bsz, n_cand, dim)

        logits = self.classifier(torch.cat([q_raw, pooled], dim=-1)).squeeze(-1)
        return logits
