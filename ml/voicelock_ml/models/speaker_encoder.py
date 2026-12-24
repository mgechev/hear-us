"""Speaker embedding & frame-level acoustic prompt bank encoders (CAM++ pretrained + on-device)."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio
from torch import nn

from voicelock_ml.config import DEFAULT_PROMPT_FRAMES, DEFAULT_SPK_EMB_DIM, SAMPLE_RATE


def _povey_window(win_length: int) -> torch.Tensor:
    return torch.hann_window(win_length).pow(0.85)


class LogMelFbank(nn.Module):
    """80-dim Kaldi-compatible log-mel filterbank (16 kHz, 25 ms/10 ms, pre-emphasis 0.97)."""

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
            mel_scale="htk",
            norm=None,
            window_fn=_povey_window,
            center=False,
        )

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """Compute mean-normalized Kaldi-like log-mel features [B, 80, T] from [B, L]."""
        w = wav.float() * 32768.0
        w = torch.cat([w[:, :1], w[:, 1:] - 0.97 * w[:, :-1]], dim=-1)
        mel_spec = self.mel(w)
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
        feats = self.blocks(self.stem(fbank))
        attn = torch.softmax(self.attn_weight(feats), dim=-1)
        mean = (feats * attn).sum(dim=-1)
        var = ((feats - mean.unsqueeze(-1)).pow(2) * attn).sum(dim=-1)
        std = torch.sqrt(var.clamp_min(1e-6))
        emb = F.normalize(self.emb_proj(torch.cat([mean, std], dim=-1)), p=2, dim=-1)

        prompt_seq = self.prompt_proj(feats)
        slot_weights = torch.softmax(self.prompt_attn(prompt_seq), dim=-1)
        tokens = torch.bmm(slot_weights, prompt_seq.transpose(1, 2))
        return emb, tokens

    def forward(self, wav: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract L2-normalized embedding [B, D_spk] and prompt bank [B, T_p, D_prompt]."""
        return self.forward_fbank(self.fbank(wav))


def _load_wespeaker_campplus() -> nn.Module:
    """Import WeSpeaker CAMPPlus without triggering optional CLI dependencies."""
    import importlib.util
    from huggingface_hub import hf_hub_download

    if "wespeaker" not in sys.modules:
        spec = importlib.util.find_spec("wespeaker")
        if spec is None or not spec.submodule_search_locations:
            raise ImportError("wespeaker package not installed")
        pkg = types.ModuleType("wespeaker")
        pkg.__path__ = list(spec.submodule_search_locations)
        sys.modules["wespeaker"] = pkg

    from wespeaker.models.campplus import CAMPPlus

    model = CAMPPlus(feat_dim=80, embed_dim=512, pooling_func="TSTP")
    ckpt = hf_hub_download("Wespeaker/wespeaker-voxceleb-campplus", "avg_model.pt")
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=False)
    for param in model.parameters():
        param.requires_grad = False
    return model.eval()


class PretrainedCAMPPlusEncoder(nn.Module):
    """Frozen VoxCeleb2 WeSpeaker CAM++ (512-dim SOTA) + trainable frame-level acoustic prompt bank."""

    def __init__(
        self,
        emb_dim: int = DEFAULT_SPK_EMB_DIM,
        prompt_dim: int = 128,
        prompt_frames: int = DEFAULT_PROMPT_FRAMES,
    ) -> None:
        super().__init__()
        self.emb_dim = emb_dim
        self.prompt_dim = prompt_dim
        self.prompt_frames = prompt_frames
        self.fbank = LogMelFbank()
        self.campp = _load_wespeaker_campplus()
        self.emb_adapter = nn.Sequential(
            nn.Linear(512, emb_dim),
            nn.LayerNorm(emb_dim),
        )
        self.token_from_emb = nn.Linear(512, prompt_dim)
        self.frame_encoder = nn.Sequential(
            nn.Conv1d(80, prompt_dim, kernel_size=5, padding=2),
            nn.GroupNorm(8, prompt_dim),
            nn.SiLU(),
            nn.Conv1d(prompt_dim, prompt_dim, kernel_size=3, padding=1),
            nn.GroupNorm(8, prompt_dim),
            nn.SiLU(),
        )
        self.prompt_attn = nn.Conv1d(prompt_dim, prompt_frames, kernel_size=1)

    def embed_frozen(self, wav: torch.Tensor) -> torch.Tensor:
        """Differentiable L2-normalized 512-dim embedding from frozen VoxCeleb2 CAM++ (zero cone collapse)."""
        self.campp.eval()
        fbank = self.fbank(wav)
        raw_out = self.campp(fbank.transpose(1, 2).float())
        raw_emb = raw_out[-1] if isinstance(raw_out, tuple) else raw_out
        return F.normalize(raw_emb, p=2, dim=-1)

    def forward_fbank(self, fbank: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract frozen VoxCeleb2 embedding [B, D_spk] and fused prompt tokens [B, T_p, D_p]."""
        self.campp.eval()
        raw_out = self.campp(fbank.transpose(1, 2).float())
        raw_emb = raw_out[-1] if isinstance(raw_out, tuple) else raw_out
        raw_emb = F.normalize(raw_emb, p=2, dim=-1).to(fbank.dtype)
        emb = F.normalize(self.emb_adapter(raw_emb), p=2, dim=-1)

        seq = self.frame_encoder(fbank)
        weights = torch.softmax(self.prompt_attn(seq), dim=-1)
        frame_tokens = torch.bmm(weights, seq.transpose(1, 2))
        tokens = frame_tokens + self.token_from_emb(raw_emb).unsqueeze(1)
        return emb, tokens

    def forward(self, wav: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract SOTA VoxCeleb2 embedding and frame-level prompt bank from waveform [B, L]."""
        return self.forward_fbank(self.fbank(wav))


class SpeakerExportWrapper(nn.Module):
    """ONNX/CoreML export wrapper accepting precomputed 80-bin log-mel [B, 80, T]."""

    def __init__(self, encoder: OnDeviceSpeakerEncoder | PretrainedCAMPPlusEncoder) -> None:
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
        feats = self._fbank(wav.cpu()).transpose(1, 2).numpy().astype(np.float32)
        raw = self._session.run(None, {self._input_name: feats})[0]
        emb = torch.from_numpy(raw).to(wav.device)
        return F.normalize(emb, p=2, dim=-1)
