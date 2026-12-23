"""Psychoacoustic Band-Split and Band-Merge modules for 16 kHz 257-bin STFT."""

from __future__ import annotations

import torch
from torch import nn

# 41 psychoacoustic bands summing to exactly 257 bins (0..8 kHz at 31.25 Hz/bin):
# - Bins 0..31  (0..1000 Hz): 2-bin resolution -> 16 bands (sharp F0 & low harmonics)
# - Bins 32..95 (1..3 kHz):   4-bin resolution -> 16 bands (formants & consonants)
# - Bins 96..191 (3..6 kHz): 16-bin resolution ->  6 bands (fricatives)
# - Bins 192..256 (6..8 kHz): 21, 22, 22 bins  ->  3 bands (air/sibilance)
TEACHER_BAND_WIDTHS: tuple[int, ...] = (
    (2,) * 16 + (4,) * 16 + (16,) * 6 + (21, 22, 22)
)

# 28 compact bands summing to exactly 257 bins for fast on-device Student:
STUDENT_BAND_WIDTHS: tuple[int, ...] = (
    (4,) * 12 + (8,) * 10 + (16,) * 4 + (32, 33)
)


def _validate_band_widths(widths: tuple[int, ...], n_freq_bins: int) -> None:
    if sum(widths) != n_freq_bins:
        raise ValueError(f"Band widths sum to {sum(widths)}, expected {n_freq_bins}")


class BandSplit(nn.Module):
    """Project each psychoacoustic frequency sub-band's complex bins into a shared embedding."""

    def __init__(
        self,
        band_widths: tuple[int, ...],
        emb_dim: int,
        n_freq_bins: int = 257,
    ) -> None:
        super().__init__()
        _validate_band_widths(band_widths, n_freq_bins)
        self.band_widths = band_widths
        self.num_bands = len(band_widths)
        self.emb_dim = emb_dim
        self.projections = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(width * 2),
                    nn.Linear(width * 2, emb_dim),
                )
                for width in band_widths
            ]
        )

    def forward(self, spec_ri: torch.Tensor) -> torch.Tensor:
        """Convert [B, 2, F, T] real/imag STFT into [B, K, T, D] sub-band embeddings."""
        # [B, 2, F, T] -> [B, T, F, 2]
        x = spec_ri.permute(0, 3, 2, 1)
        band_outs: list[torch.Tensor] = []
        offset = 0
        for width, proj in zip(self.band_widths, self.projections):
            sub = x[:, :, offset : offset + width, :].reshape(x.shape[0], x.shape[1], width * 2)
            band_outs.append(proj(sub))
            offset += width
        # Stack to [B, K, T, D]
        return torch.stack(band_outs, dim=1)


class BandMerge(nn.Module):
    """Map [B, K, T, D] sub-band embeddings back into full 257-bin complex spectral delta/mask."""

    def __init__(
        self,
        band_widths: tuple[int, ...],
        emb_dim: int,
        hidden_dim: int | None = None,
        n_freq_bins: int = 257,
    ) -> None:
        super().__init__()
        _validate_band_widths(band_widths, n_freq_bins)
        self.band_widths = band_widths
        hid = hidden_dim or emb_dim * 2
        self.decoders = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(emb_dim),
                    nn.Linear(emb_dim, hid),
                    nn.SiLU(),
                    nn.Linear(hid, width * 4),  # complex mask (2) + complex residual (2)
                )
                for width in band_widths
            ]
        )

    def forward(self, band_feat: torch.Tensor, mix_spec_ri: torch.Tensor) -> torch.Tensor:
        """Predict refined complex spectrogram [B, 2, F, T] via complex mask + residual."""
        bsz, _, time_steps, _ = band_feat.shape
        out_bands: list[torch.Tensor] = []
        offset = 0
        for idx, (width, dec) in enumerate(zip(self.band_widths, self.decoders)):
            raw = dec(band_feat[:, idx])  # [B, T, width*4]
            raw = raw.view(bsz, time_steps, width, 4).permute(0, 3, 2, 1)  # [B, 4, W, T]
            mask_r = torch.tanh(raw[:, 0]) * 2.0
            mask_i = torch.tanh(raw[:, 1]) * 2.0
            res_r = raw[:, 2]
            res_i = raw[:, 3]

            mix_r = mix_spec_ri[:, 0, offset : offset + width, :]
            mix_i = mix_spec_ri[:, 1, offset : offset + width, :]
            est_r = mask_r * mix_r - mask_i * mix_i + res_r
            est_i = mask_r * mix_i + mask_i * mix_r + res_i
            out_bands.append(torch.stack([est_r, est_i], dim=1))
            offset += width
        return torch.cat(out_bands, dim=2)
