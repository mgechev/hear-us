"""VoiceLock-BSRNN: High-capacity (~12M, <22MB INT8) Band-Split RNN Target Speaker Extractor.

Uses Band-Split STFT (41 psychoacoustic bands) + dual-path Frequency-BiLSTM + Time-BiLSTM/GRU
+ per-layer Band-Specific FiLM & Positive/Negative speaker conditioning from frozen VoxCeleb2 CAM++.
Designed for fast convergence on harmonic speech separation AND low-latency CoreML ANE / ONNX streaming.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn

from voicelock_ml.config import AudioConfig, DEFAULT_SPK_EMB_DIM
from voicelock_ml.models.band_split import BandSplit, TEACHER_BAND_WIDTHS
from voicelock_ml.models.heads import DualSpectralHead, SpeakerPresenceHead
from voicelock_ml.models.speaker_encoder import OnDeviceSpeakerEncoder, PretrainedCAMPPlusEncoder
from voicelock_ml.models.stft import ComplexSTFT
from voicelock_ml.models.teacher import VoiceLockOutput


@dataclass(frozen=True)
class BSRNNStudentConfig:
    """Configuration for high-capacity on-device VoiceLock-BSRNN Student (<25 MB INT8)."""

    audio: AudioConfig = field(default_factory=AudioConfig)
    emb_dim: int = 128
    hidden_dim: int = 192
    num_layers: int = 6
    spk_emb_dim: int = 512
    use_pretrained_campp: bool = True
    causal_time: bool = False  # Chunked 1.28-1.6s COLA window uses full chunk context cleanly!
    dropout: float = 0.05


class BandSpkFiLM(nn.Module):
    """Band-specific FiLM + Positive/Negative gating conditioned on VoxCeleb2 CAM++ embeddings."""

    def __init__(self, emb_dim: int, spk_emb_dim: int, num_bands: int) -> None:
        super().__init__()
        self.band_code = nn.Parameter(torch.randn(1, num_bands, 1, emb_dim) * 0.02)
        self.spk_proj = nn.Sequential(
            nn.Linear(spk_emb_dim * 3, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
            nn.SiLU(),
        )
        self.film = nn.Sequential(
            nn.Linear(emb_dim * 2, emb_dim * 2),
            nn.SiLU(),
            nn.Linear(emb_dim * 2, emb_dim * 2),
        )
        nn.init.normal_(self.film[-1].weight, std=0.02)
        nn.init.zeros_(self.film[-1].bias)

    def forward(self, x: torch.Tensor, pos_emb: torch.Tensor, neg_emb: torch.Tensor) -> torch.Tensor:
        """Modulate [B, K, T, D] using [pos, neg, pos - neg] contrastive speaker representation."""
        bsz, bands, _time, dim = x.shape
        contrast = torch.cat([pos_emb, neg_emb, pos_emb - neg_emb], dim=-1)  # [B, 3*D_spk]
        spk = self.spk_proj(contrast).view(bsz, 1, 1, dim).expand(bsz, bands, 1, dim)
        bc = self.band_code[:, :bands, :, :].expand(bsz, bands, 1, dim)
        gamma, beta = self.film(torch.cat([spk, bc], dim=-1)).chunk(2, dim=-1)
        return x * (1.0 + gamma) + beta


class DualPathBSRNNBlock(nn.Module):
    """Single BSRNN block: Speaker FiLM -> Time RNN -> Frequency BiLSTM (harmonic tracking)."""

    def __init__(
        self,
        emb_dim: int,
        hidden_dim: int,
        spk_emb_dim: int,
        num_bands: int,
        causal_time: bool = False,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.film = BandSpkFiLM(emb_dim, spk_emb_dim, num_bands)

        # Time-axis RNN (tracks speaker continuity over frames)
        self.time_norm = nn.GroupNorm(1, emb_dim)
        self.time_rnn = nn.LSTM(
            emb_dim,
            hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=not causal_time,
        )
        time_out = hidden_dim * (1 if causal_time else 2)
        self.time_proj = nn.Linear(time_out, emb_dim)

        # Frequency-axis BiLSTM (tracks pitch & harmonics across all 41 bands)
        self.freq_norm = nn.GroupNorm(1, emb_dim)
        self.freq_rnn = nn.LSTM(
            emb_dim,
            hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.freq_proj = nn.Linear(hidden_dim * 2, emb_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, pos_emb: torch.Tensor, neg_emb: torch.Tensor) -> torch.Tensor:
        """Process [B, K, T, D] with speaker FiLM, time RNN, and frequency BiLSTM."""
        bsz, bands, time_steps, dim = x.shape
        x = self.film(x, pos_emb, neg_emb)

        # 1. Time axis: [B*K, T, D]
        xt = x.reshape(bsz * bands, time_steps, dim)
        xt_n = self.time_norm(xt.transpose(1, 2)).transpose(1, 2)
        self.time_rnn.flatten_parameters()
        xt_out, _ = self.time_rnn(xt_n)
        x = x + self.drop(self.time_proj(xt_out)).reshape(bsz, bands, time_steps, dim)

        # 2. Frequency axis: [B*T, K, D]
        xf = x.permute(0, 2, 1, 3).contiguous().reshape(bsz * time_steps, bands, dim)
        xf_n = self.freq_norm(xf.transpose(1, 2)).transpose(1, 2)
        self.freq_rnn.flatten_parameters()
        xf_out, _ = self.freq_rnn(xf_n)
        xf_res = self.drop(self.freq_proj(xf_out)).reshape(bsz, time_steps, bands, dim).permute(0, 2, 1, 3)
        return x + xf_res


class VoiceLockBSRNN(nn.Module):
    """High-capacity Band-Split RNN Target Speaker Extractor for on-device hearing-aid streaming."""

    def __init__(self, config: BSRNNStudentConfig | None = None) -> None:
        super().__init__()
        self.cfg = config or BSRNNStudentConfig()
        audio = self.cfg.audio
        self.band_widths = TEACHER_BAND_WIDTHS
        num_bands = len(self.band_widths)

        self.stft = ComplexSTFT(audio.n_fft, audio.hop_length, audio.win_length)
        self.band_split = BandSplit(self.band_widths, self.cfg.emb_dim, audio.n_freq_bins)
        self.speaker_encoder = (
            PretrainedCAMPPlusEncoder(
                emb_dim=self.cfg.spk_emb_dim,
                prompt_dim=self.cfg.emb_dim,
                prompt_frames=16,
            )
            if self.cfg.use_pretrained_campp
            else OnDeviceSpeakerEncoder(
                emb_dim=self.cfg.spk_emb_dim,
                prompt_dim=self.cfg.emb_dim,
                prompt_frames=16,
            )
        )
        self.blocks = nn.ModuleList(
            [
                DualPathBSRNNBlock(
                    emb_dim=self.cfg.emb_dim,
                    hidden_dim=self.cfg.hidden_dim,
                    spk_emb_dim=self.cfg.spk_emb_dim,
                    num_bands=num_bands,
                    causal_time=self.cfg.causal_time,
                    dropout=self.cfg.dropout,
                )
                for _ in range(self.cfg.num_layers)
            ]
        )
        self.spectral_head = DualSpectralHead(self.band_widths, self.cfg.emb_dim, audio.n_freq_bins)
        self.presence_rnn = nn.LSTM(
            self.cfg.emb_dim, self.cfg.emb_dim // 2, num_layers=1, batch_first=True, bidirectional=True
        )
        self.presence_head = SpeakerPresenceHead(self.cfg.emb_dim, self.cfg.spk_emb_dim, num_heads=4)

    def _embed_wav(self, wav: torch.Tensor) -> torch.Tensor:
        embed_fn = getattr(self.speaker_encoder, "embed_frozen", None)
        if callable(embed_fn):
            return embed_fn(wav)
        emb, _ = self.speaker_encoder(wav)
        return emb

    def _pool_enroll_embs(self, enrolls: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Encode [B, K, L] enrollments with frozen 512-d CAM++ and average over valid slots."""
        bsz, n_slots, length = enrolls.shape
        embs = self._embed_wav(enrolls.reshape(bsz * n_slots, length)).reshape(bsz, n_slots, -1)
        mask_f = mask.float()
        w = mask_f / mask_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
        mean_emb = F.normalize((embs * w.unsqueeze(-1)).sum(dim=1), p=2, dim=-1)
        has_any = (mask_f.sum(dim=-1, keepdim=True) > 0.5).float()
        return mean_emb * has_any

    def forward_spectral(
        self,
        mix_spec: torch.Tensor,
        pos_emb: torch.Tensor,
        neg_emb: torch.Tensor,
        cand_embs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """ONNX/CoreML-friendly spectral forward: [B, 2, 257, T] + embeddings -> specs + presence."""
        band_feat = self.band_split(mix_spec)  # [B, 41, T, D]
        shared_feat = band_feat
        x = band_feat
        for block in self.blocks:
            x = block(x, pos_emb, neg_emb)
        iso_spec, res_spec = self.spectral_head(x, mix_spec)

        self.presence_rnn.flatten_parameters()
        uncond_t, _ = self.presence_rnn(shared_feat.mean(dim=1))  # [B, T, D]
        presence_logits = self.presence_head(uncond_t.unsqueeze(1), cand_embs)
        return iso_spec, res_spec, presence_logits, x.mean(dim=1)

    def forward(
        self,
        mixture: torch.Tensor,
        pos_enrolls: torch.Tensor,
        pos_mask: torch.Tensor,
        neg_enrolls: torch.Tensor,
        neg_mask: torch.Tensor,
        cand_enrolls: torch.Tensor | None = None,
    ) -> VoiceLockOutput:
        """End-to-end waveform forward matching VoiceLockTeacher/Student contract."""
        length = mixture.shape[-1]
        mix_spec = self.stft.stft(mixture)
        pos_emb = self._pool_enroll_embs(pos_enrolls, pos_mask)
        neg_emb = self._pool_enroll_embs(neg_enrolls, neg_mask)

        if cand_enrolls is not None:
            bsz, n_c, l_c = cand_enrolls.shape
            cand_embs = self._embed_wav(cand_enrolls.reshape(bsz * n_c, l_c)).reshape(bsz, n_c, -1)
        else:
            cand_embs = pos_emb.unsqueeze(1)

        iso_spec, res_spec, presence_logits, time_feat = self.forward_spectral(
            mix_spec, pos_emb, neg_emb, cand_embs
        )
        return VoiceLockOutput(
            isolated_wav=self.stft.istft(iso_spec, length=length),
            residual_wav=self.stft.istft(res_spec, length=length),
            isolated_spec=iso_spec,
            residual_spec=res_spec,
            presence_logits=presence_logits if cand_enrolls is not None else None,
            tf_features=time_feat,
        )


class BSRNNExportWrapper(nn.Module):
    """Minimal 4-input ONNX/CoreML export wrapper for VoiceLock-BSRNN Student."""

    def __init__(self, model: VoiceLockBSRNN) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        mix_spec: torch.Tensor,
        pos_emb: torch.Tensor,
        neg_emb: torch.Tensor,
        cand_embs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        iso_spec, res_spec, presence_logits, _ = self.model.forward_spectral(
            mix_spec, pos_emb, neg_emb, cand_embs
        )
        return iso_spec, res_spec, presence_logits
