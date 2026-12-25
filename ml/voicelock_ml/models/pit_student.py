"""VoiceLock-PIT-Student: Ultra-fast (<15 MB, CoreML RTF ~0.13) 2-speaker PIT Denoising Separator.

Paired with frozen VoxCeleb2 WeSpeaker CAM++ (7.5 MB INT8) at inference for:
- Positive/Negative speaker selection (+4.6 dB gain)
- Multi-speaker arbitrary selection (k in {0, 1, 2}, All Voices, Mute My Voice)
- Target-absent silence gating (~40 dB suppression)
- Familiar-voice presence detection & Guest N clustering
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import nn

from voicelock_ml.config import AudioConfig
from voicelock_ml.models.band_split import STUDENT_BAND_WIDTHS, TEACHER_BAND_WIDTHS, BandSplit
from voicelock_ml.models.heads import DualSpectralHead
from voicelock_ml.models.stft import ComplexSTFT
from voicelock_ml.models.tf_backbone import AxisAttentionBlock


@dataclass(frozen=True)
class PITStudentConfig:
    """Configuration for compact on-device PIT denoising separator."""

    audio: AudioConfig = field(default_factory=AudioConfig)
    emb_dim: int = 128
    num_blocks: int = 6
    num_heads: int = 4
    ffn_dim: int = 256
    conv_kernel: int = 4
    use_high_res_bands: bool = False  # 32 bands -> CoreML RTF ~0.13, CPU INT8 RTF ~0.29!
    dropout: float = 0.05


class PITLocoformerBlock(nn.Module):
    """Pure Frequency + Time TF-Locoformer block (zero conditioning bottleneck)."""

    def __init__(
        self,
        emb_dim: int,
        num_heads: int = 4,
        ffn_dim: int = 256,
        conv_kernel: int = 4,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.freq_block = AxisAttentionBlock(emb_dim, num_heads, ffn_dim, conv_kernel, dropout=dropout)
        self.time_block = AxisAttentionBlock(emb_dim, num_heads, ffn_dim, conv_kernel, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Transform [B, K, T, D] along frequency then time."""
        bsz, bands, time_steps, dim = x.shape
        xf = x.permute(0, 2, 1, 3).contiguous().reshape(bsz * time_steps, bands, dim)
        xf = self.freq_block(xf).reshape(bsz, time_steps, bands, dim).permute(0, 2, 1, 3).contiguous()
        xt = xf.reshape(bsz * bands, time_steps, dim)
        return self.time_block(xt).reshape(bsz, bands, time_steps, dim)


class VoiceLockPITStudent(nn.Module):
    """Separates noisy/reverberant audio into 2 clean denoised speaker stems [B, 2, L]."""

    def __init__(self, config: PITStudentConfig | None = None) -> None:
        super().__init__()
        self.cfg = config or PITStudentConfig()
        audio = self.cfg.audio
        bands = TEACHER_BAND_WIDTHS if self.cfg.use_high_res_bands else STUDENT_BAND_WIDTHS

        self.stft = ComplexSTFT(audio.n_fft, audio.hop_length, audio.win_length)
        self.band_split = BandSplit(bands, self.cfg.emb_dim, audio.n_freq_bins)
        self.blocks = nn.ModuleList(
            [
                PITLocoformerBlock(
                    emb_dim=self.cfg.emb_dim,
                    num_heads=self.cfg.num_heads,
                    ffn_dim=self.cfg.ffn_dim,
                    conv_kernel=self.cfg.conv_kernel,
                    dropout=self.cfg.dropout,
                )
                for _ in range(self.cfg.num_blocks)
            ]
        )
        self.spectral_head = DualSpectralHead(bands, self.cfg.emb_dim, audio.n_freq_bins)

    def forward_spectral(self, mix_spec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """ONNX/CoreML-native forward: [B, 2, 257, T] -> (stem0_spec, stem1_spec)."""
        x = self.band_split(mix_spec)
        for block in self.blocks:
            x = block(x)
        return self.spectral_head(x, mix_spec)

    def forward(self, mixture: torch.Tensor) -> torch.Tensor:
        """Separate waveform [B, L] into two clean denoised stems [B, 2, L]."""
        length = mixture.shape[-1]
        mix_spec = self.stft.stft(mixture)
        spec0, spec1 = self.forward_spectral(mix_spec)
        wav0 = self.stft.istft(spec0, length=length)
        wav1 = self.stft.istft(spec1, length=length)
        return torch.stack([wav0, wav1], dim=1)


class PITStudentExportWrapper(nn.Module):
    """Minimal single-input ONNX/CoreML wrapper: mix_spec -> (stem0_spec, stem1_spec)."""

    def __init__(self, model: VoiceLockPITStudent) -> None:
        super().__init__()
        self.model = model

    def forward(self, mix_spec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.model.forward_spectral(mix_spec)
