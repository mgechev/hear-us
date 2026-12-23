"""Speaker embedding & frame-level acoustic prompt bank encoders (PyTorch + WeSpeaker ONNX)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio
from torch import nn

from voicelock_ml.config import DEFAULT_PROMPT_FRAMES, DEFAULT_SPK_EMB_DIM, SAMPLE_RATE


class LogMelFbank(nn.Module):
    """80-dim log-mel filterbank compatible with WeSpeaker / CAM++ (16 kHz, 25 ms/10 ms)."""

    def __init__(self, sample_rate: int = SAMPLE_RATE, n_mels: int = 80) -> None:
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=512,
            win_length=400,
            hop_length=160,
            n_mels=n_mels,
            f_min=20.0,
            f_max=7600.0,
            power=2.0,
        )

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """Compute mean-normalized log-mel features [B, n_mels, T] from [B, L]."""
        mel_spec = self.mel(wav.float())
        log_mel = torch.log(mel_spec.clamp_min(1e-6))
        return log_mel - log_mel.mean(dim=-1, keepdim=True)


class _CAMBlock(nn.Module):
    """Context-Aware Masking residual conv block (lightweight CAM++ building block)."""

    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1) -> None:
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=padding, dilation=dilation)
        self.norm1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, 1)
        self.norm2 = nn.BatchNorm1d(channels)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(channels, channels // 4, 1),
            nn.SiLU(),
            nn.Conv1d(channels // 4, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return F.silu(x + h * self.gate(h))


class OnDeviceSpeakerEncoder(nn.Module):
    """Compact CAM++-style encoder producing global L2 embeddings and T_p frame prompt tokens."""

    def __init__(
        self,
        emb_dim: int = DEFAULT_SPK_EMB_DIM,
        prompt_dim: int = 128,
        prompt_frames: int = DEFAULT_PROMPT_FRAMES,
        channels: int = 192,
    ) -> None:
        super().__init__()
        self.emb_dim = emb_dim
        self.prompt_dim = prompt_dim
        self.prompt_frames = prompt_frames
        self.fbank = LogMelFbank()
        self.stem = nn.Sequential(
            nn.Conv1d(80, channels, kernel_size=5, padding=2),
            nn.BatchNorm1d(channels),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(
            _CAMBlock(channels, kernel_size=3, dilation=1),
            _CAMBlock(channels, kernel_size=3, dilation=2),
            _CAMBlock(channels, kernel_size=3, dilation=3),
            _CAMBlock(channels, kernel_size=3, dilation=1),
        )
        self.attn_weight = nn.Conv1d(channels, channels, kernel_size=1)
        self.emb_proj = nn.Sequential(
            nn.Linear(channels * 2, emb_dim),
            nn.BatchNorm1d(emb_dim),
        )
        self.prompt_proj = nn.Sequential(
            nn.Conv1d(channels, prompt_dim, kernel_size=1),
            nn.GroupNorm(8, prompt_dim),
            nn.SiLU(),
        )
        self.prompt_attn = nn.Conv1d(prompt_dim, prompt_frames, kernel_size=1)

    def forward_fbank(self, fbank: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """ONNX/CoreML-safe forward from mean-normalized log-mel [B, 80, T]."""
        feats = self.blocks(self.stem(fbank))  # [B, C, T]
        attn = torch.softmax(self.attn_weight(feats), dim=-1)
        mean = (feats * attn).sum(dim=-1)
        var = ((feats - mean.unsqueeze(-1)).pow(2) * attn).sum(dim=-1)
        std = torch.sqrt(var.clamp_min(1e-6))
        emb = F.normalize(self.emb_proj(torch.cat([mean, std], dim=-1)), p=2, dim=-1)

        prompt_seq = self.prompt_proj(feats)  # [B, D_prompt, T]
        slot_weights = torch.softmax(self.prompt_attn(prompt_seq), dim=-1)  # [B, T_p, T]
        tokens = torch.bmm(slot_weights, prompt_seq.transpose(1, 2))  # [B, T_p, D_prompt]
        return emb, tokens

    def forward(self, wav: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract L2-normalized embedding [B, D_spk] and prompt bank [B, T_p, D_prompt]."""
        return self.forward_fbank(self.fbank(wav))


class SpeakerExportWrapper(nn.Module):
    """ONNX/CoreML export wrapper accepting precomputed 80-bin log-mel [B, 80, T]."""

    def __init__(self, encoder: OnDeviceSpeakerEncoder) -> None:
        super().__init__()
        self.encoder = encoder

    def forward(self, fbank: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.encoder.forward_fbank(fbank)


class PretrainedWeSpeakerONNX:
    """Frozen WeSpeaker ONNX wrapper (ResNet293-LM / CAM++) for SOTA speaker similarity."""

    def __init__(self, onnx_path: str | Path, providers: list[str] | None = None) -> None:
        import onnxruntime as ort

        self._session = ort.InferenceSession(
            str(onnx_path),
            providers=providers or ["CPUExecutionProvider"],
        )
        self._input_name = self._session.get_inputs()[0].name
        self._fbank = LogMelFbank()

    @torch.no_grad()
    def embed(self, wav: torch.Tensor) -> torch.Tensor:
        """Compute L2-normalized speaker embeddings [B, D] via WeSpeaker ONNX."""
        feats = self._fbank(wav.cpu()).transpose(1, 2).numpy().astype(np.float32)  # [B, T, 80]
        raw = self._session.run(None, {self._input_name: feats})[0]
        emb = torch.from_numpy(raw).to(wav.device)
        return F.normalize(emb, p=2, dim=-1)
