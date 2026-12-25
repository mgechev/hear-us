"""Perceptual PIT losses preventing amplitude collapse and preserving consonant intelligibility."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from voicelock_ml.config import SAMPLE_RATE
from voicelock_ml.losses.sisdr import si_sdr_loss, snr_loss

EPS = 1e-7
HF_EMPHASIS_HZ = 2000.0
HF_EMPHASIS_WEIGHT = 2.0


class PowerLawComplexSTFTLoss(nn.Module):
    """Power-law (p=0.3) compressed complex + HF-weighted multi-resolution STFT loss."""

    def __init__(
        self,
        fft_sizes: tuple[int, ...] = (256, 512, 1024),
        hop_sizes: tuple[int, ...] = (64, 128, 256),
        win_lengths: tuple[int, ...] = (256, 512, 1024),
        compression_p: float = 0.3,
        sample_rate: int = SAMPLE_RATE,
    ) -> None:
        super().__init__()
        self.fft_sizes = fft_sizes
        self.hop_sizes = hop_sizes
        self.win_lengths = win_lengths
        self.compression_p = compression_p
        self.sample_rate = sample_rate

    def _freq_weights(self, n_fft: int, device: torch.device) -> torch.Tensor:
        n_bins = n_fft // 2 + 1
        freqs = torch.linspace(0.0, self.sample_rate / 2.0, n_bins, device=device)
        weights = torch.where(freqs >= HF_EMPHASIS_HZ, HF_EMPHASIS_WEIGHT, 1.0)
        return weights.view(1, n_bins, 1)

    def _single_res(
        self, est: torch.Tensor, target: torch.Tensor, n_fft: int, hop: int, win_len: int
    ) -> torch.Tensor:
        window = torch.hann_window(win_len, device=est.device, dtype=torch.float32)
        est_s = torch.stft(est.float(), n_fft, hop_length=hop, win_length=win_len, window=window, return_complex=True)
        tgt_s = torch.stft(target.float(), n_fft, hop_length=hop, win_length=win_len, window=window, return_complex=True)

        est_mag = torch.sqrt(est_s.real.pow(2) + est_s.imag.pow(2) + EPS)
        tgt_mag = torch.sqrt(tgt_s.real.pow(2) + tgt_s.imag.pow(2) + EPS)

        p = self.compression_p
        est_mag_c = est_mag.pow(p)
        tgt_mag_c = tgt_mag.pow(p)

        scale_e = est_mag_c / (est_mag + EPS)
        scale_t = tgt_mag_c / (tgt_mag + EPS)
        est_r_c, est_i_c = est_s.real * scale_e, est_s.imag * scale_e
        tgt_r_c, tgt_i_c = tgt_s.real * scale_t, tgt_s.imag * scale_t

        fw = self._freq_weights(n_fft, est.device)
        mag_loss = ((est_mag_c - tgt_mag_c).abs() * fw).mean(dim=(1, 2))
        comp_loss = (
            ((est_r_c - tgt_r_c).abs() * fw).mean(dim=(1, 2))
            + ((est_i_c - tgt_i_c).abs() * fw).mean(dim=(1, 2))
        )
        return mag_loss + 0.5 * comp_loss

    def forward(self, est: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Return per-example [B] power-law compressed complex STFT loss."""
        losses = [
            self._single_res(est, target, n_fft, hop, win)
            for n_fft, hop, win in zip(self.fft_sizes, self.hop_sizes, self.win_lengths)
        ]
        return torch.stack(losses, dim=0).mean(dim=0)


def log_rms_preservation_loss(est: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Penalize log-RMS mismatch [B] so quiet speakers never collapse toward silence."""
    est_rms = torch.sqrt(est.float().pow(2).mean(dim=-1) + 1e-8)
    tgt_rms = torch.sqrt(target.float().pow(2).mean(dim=-1) + 1e-8)
    return (torch.log(est_rms + 1e-4) - torch.log(tgt_rms + 1e-4)).abs()


class FrozenWavLMPerceptualLoss(nn.Module):
    """Multi-layer frozen WavLM speech representation loss for phonetic & Whisper clarity."""

    def __init__(
        self,
        model_name: str = "microsoft/wavlm-base-plus",
        layer_indices: tuple[int, ...] = (2, 4, 6, 8, 10, 12),
    ) -> None:
        super().__init__()
        from transformers import WavLMModel

        self.backbone = WavLMModel.from_pretrained(model_name)
        self.backbone.eval()
        for param in self.backbone.parameters():
            param.requires_grad_(False)
        self.layer_indices = layer_indices

    def train(self, mode: bool = True) -> FrozenWavLMPerceptualLoss:
        super().train(mode)
        self.backbone.eval()
        return self

    @staticmethod
    def _normalize_wav(wav: torch.Tensor) -> torch.Tensor:
        wav_f = wav.float()
        mean = wav_f.mean(dim=-1, keepdim=True)
        std = wav_f.std(dim=-1, keepdim=True).clamp_min(1e-5)
        return (wav_f - mean) / std

    def _extract_layers(self, wav: torch.Tensor) -> list[torch.Tensor]:
        out = self.backbone(self._normalize_wav(wav), output_hidden_states=True)
        states = out.hidden_states
        return [states[i] for i in self.layer_indices if i < len(states)]

    def forward(self, est: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Return per-example [B] phonetic representation distance."""
        est_layers = self._extract_layers(est)
        with torch.no_grad():
            tgt_layers = self._extract_layers(target)
        per_layer = []
        for fe, ft in zip(est_layers, tgt_layers):
            l1 = (fe.float() - ft.float()).abs().mean(dim=(1, 2))
            cos = 1.0 - F.cosine_similarity(fe.float(), ft.float(), dim=-1).mean(dim=-1)
            per_layer.append(0.5 * l1 + 0.5 * cos)
        return torch.stack(per_layer, dim=0).mean(dim=0)


@dataclass(frozen=True)
class PerceptualPITWeights:
    """Loss weights balancing separation, scale fidelity, consonant clarity, and phonetics."""

    sisdr: float = 0.50
    snr: float = 0.25
    log_rms: float = 2.00
    power_stft: float = 4.00
    wavlm: float = 2.50
    silence: float = 0.20


class PerceptualPITLoss(nn.Module):
    """Scale-preserving, consonant-aware 2-speaker PIT loss with optional frozen WavLM term."""

    def __init__(
        self,
        weights: PerceptualPITWeights | None = None,
        wavlm_loss: FrozenWavLMPerceptualLoss | None = None,
    ) -> None:
        super().__init__()
        self.w = weights or PerceptualPITWeights()
        self.stft = PowerLawComplexSTFTLoss()
        self.wavlm = wavlm_loss

    def _pair_base_cost(self, e: torch.Tensor, r: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
        active_cost = (
            self.w.sisdr * si_sdr_loss(e, r)
            + self.w.snr * snr_loss(e, r)
            + self.w.log_rms * log_rms_preservation_loss(e, r)
            + self.w.power_stft * self.stft(e, r)
        )
        sil_db = 10.0 * torch.log10(e.float().pow(2).mean(dim=-1) + 1e-6).clamp(min=-35.0) + 35.0
        return active * active_cost + (1.0 - active) * (self.w.silence * sil_db)

    def forward(
        self,
        est: torch.Tensor,
        ref: torch.Tensor,
        is_single: torch.Tensor,
    ) -> torch.Tensor:
        """Compute minimum-permutation perceptual PIT loss over [B, 2, L] waveforms."""
        ones = torch.ones_like(is_single)
        act2 = 1.0 - is_single

        p0 = self._pair_base_cost(est[:, 0], ref[:, 0], ones) + self._pair_base_cost(est[:, 1], ref[:, 1], act2)
        p1 = self._pair_base_cost(est[:, 0], ref[:, 1], act2) + self._pair_base_cost(est[:, 1], ref[:, 0], ones)
        base_min = torch.minimum(p0, p1)

        if self.wavlm is None or self.w.wavlm <= 0.0:
            return base_min.mean()

        swap = (p1 < p0).view(-1, 1)
        e0 = torch.where(swap, est[:, 1], est[:, 0])
        e1 = torch.where(swap, est[:, 0], est[:, 1])
        w0 = self.wavlm(e0, ref[:, 0])
        w1 = self.wavlm(e1, ref[:, 1]) * act2
        return (base_min + self.w.wavlm * (w0 + w1)).mean()
