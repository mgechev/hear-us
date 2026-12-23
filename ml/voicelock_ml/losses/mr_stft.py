"""Multi-resolution complex STFT magnitude + phase/real-imag spectral loss."""

from __future__ import annotations

import torch
from torch import nn

EPS = 1e-7


class MultiResolutionComplexSTFTLoss(nn.Module):
    """Computes L1 spectral magnitude + complex real/imag distance across multiple FFT sizes."""

    def __init__(
        self,
        fft_sizes: tuple[int, ...] = (256, 512, 1024),
        hop_sizes: tuple[int, ...] = (64, 128, 256),
        win_lengths: tuple[int, ...] = (256, 512, 1024),
        complex_weight: float = 0.5,
    ) -> None:
        super().__init__()
        self.fft_sizes = fft_sizes
        self.hop_sizes = hop_sizes
        self.win_lengths = win_lengths
        self.complex_weight = complex_weight

    def _single_res_loss(
        self, est: torch.Tensor, target: torch.Tensor, n_fft: int, hop: int, win_len: int
    ) -> torch.Tensor:
        window = torch.hann_window(win_len, device=est.device, dtype=torch.float32)
        est_s = torch.stft(
            est.float(), n_fft, hop_length=hop, win_length=win_len, window=window, return_complex=True
        )
        tgt_s = torch.stft(
            target.float(), n_fft, hop_length=hop, win_length=win_len, window=window, return_complex=True
        )
        est_mag = torch.sqrt(est_s.real.pow(2) + est_s.imag.pow(2) + EPS)
        tgt_mag = torch.sqrt(tgt_s.real.pow(2) + tgt_s.imag.pow(2) + EPS)

        mag_l1 = (est_mag - tgt_mag).abs().mean(dim=(1, 2))
        log_mag_l1 = (torch.log(est_mag + 1e-5) - torch.log(tgt_mag + 1e-5)).abs().mean(dim=(1, 2))
        comp_l1 = (
            (est_s.real - tgt_s.real).abs().mean(dim=(1, 2))
            + (est_s.imag - tgt_s.imag).abs().mean(dim=(1, 2))
        )
        return mag_l1 + 0.25 * log_mag_l1 + self.complex_weight * comp_l1

    def forward(self, est: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Return per-example [B] multi-resolution complex STFT loss."""
        losses = [
            self._single_res_loss(est, target, n_fft, hop, win)
            for n_fft, hop, win in zip(self.fft_sizes, self.hop_sizes, self.win_lengths)
        ]
        return torch.stack(losses, dim=0).mean(dim=0)
