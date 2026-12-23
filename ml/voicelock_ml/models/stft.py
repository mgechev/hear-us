"""Complex STFT / ISTFT front-end with exact length preservation and ONNX-safe real tensors."""

from __future__ import annotations

import torch
from torch import nn

from voicelock_ml.config import HOP_LENGTH, N_FFT, WIN_LENGTH


class ComplexSTFT(nn.Module):
    """Computes complex STFT as [B, 2, F, T] (Real, Imag) and exact inverse ISTFT."""

    def __init__(
        self,
        n_fft: int = N_FFT,
        hop_length: int = HOP_LENGTH,
        win_length: int = WIN_LENGTH,
    ) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.register_buffer("window", torch.hann_window(win_length), persistent=False)

    def stft(self, wav: torch.Tensor) -> torch.Tensor:
        """Transform waveform [B, L] into stacked real/imag spectrogram [B, 2, F, T]."""
        spec = torch.stft(
            wav.float(),
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window.to(wav.device, dtype=torch.float32),
            center=True,
            return_complex=True,
        )
        return torch.stack([spec.real, spec.imag], dim=1)

    def istft(self, spec_ri: torch.Tensor, length: int) -> torch.Tensor:
        """Reconstruct waveform [B, L] from stacked real/imag spectrogram [B, 2, F, T]."""
        complex_spec = torch.complex(spec_ri[:, 0].float(), spec_ri[:, 1].float())
        return torch.istft(
            complex_spec,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window.to(spec_ri.device, dtype=torch.float32),
            center=True,
            length=length,
        )
