"""VoiceLock-Student: Compact (<30 MB) causal+lookahead streaming model for ONNX & CoreML."""

from __future__ import annotations

import torch
from torch import nn

from voicelock_ml.config import StudentConfig
from voicelock_ml.models.band_split import STUDENT_BAND_WIDTHS, TEACHER_BAND_WIDTHS, BandSplit
from voicelock_ml.models.heads import DualSpectralHead, SpeakerPresenceHead
from voicelock_ml.models.prompt_utils import encode_candidate_embeddings, encode_prompt_bank
from voicelock_ml.models.speaker_encoder import OnDeviceSpeakerEncoder, PretrainedCAMPPlusEncoder
from voicelock_ml.models.stft import ComplexSTFT
from voicelock_ml.models.teacher import VoiceLockOutput
from voicelock_ml.models.tf_backbone import AxisAttentionBlock, TFLocoformerBlock


class VoiceLockStudent(nn.Module):
    """Zero-WavLM compact Band-Split TF-Locoformer with 250-500 ms streaming lookahead."""

    def __init__(self, config: StudentConfig | None = None) -> None:
        super().__init__()
        self.cfg = config or StudentConfig()
        audio = self.cfg.audio
        band_widths = TEACHER_BAND_WIDTHS if self.cfg.use_high_res_bands else STUDENT_BAND_WIDTHS

        self.stft = ComplexSTFT(audio.n_fft, audio.hop_length, audio.win_length)
        self.band_split = BandSplit(band_widths, self.cfg.emb_dim, audio.n_freq_bins)
        self.speaker_encoder = (
            PretrainedCAMPPlusEncoder(
                emb_dim=self.cfg.spk_emb_dim,
                prompt_dim=self.cfg.emb_dim,
                prompt_frames=self.cfg.prompt_frames,
            )
            if self.cfg.use_pretrained_campp
            else OnDeviceSpeakerEncoder(
                emb_dim=self.cfg.spk_emb_dim,
                prompt_dim=self.cfg.emb_dim,
                prompt_frames=self.cfg.prompt_frames,
                channels=144,
            )
        )
        self.blocks = nn.ModuleList(
            [
                TFLocoformerBlock(
                    emb_dim=self.cfg.emb_dim,
                    spk_emb_dim=self.cfg.spk_emb_dim,
                    prompt_dim=self.cfg.emb_dim,
                    num_heads=self.cfg.num_heads,
                    ffn_dim=self.cfg.ffn_dim,
                    conv_kernel=self.cfg.conv_kernel,
                    dropout=self.cfg.dropout,
                    lookahead_frames=self.cfg.lookahead_frames,
                    num_bands=len(band_widths),
                )
                for _ in range(self.cfg.num_blocks)
            ]
        )
        self.spectral_head = DualSpectralHead(band_widths, self.cfg.emb_dim, audio.n_freq_bins)
        self.presence_time_enc = AxisAttentionBlock(
            emb_dim=self.cfg.emb_dim,
            num_heads=self.cfg.num_heads,
            ffn_dim=self.cfg.ffn_dim,
            conv_kernel=self.cfg.conv_kernel,
            dropout=self.cfg.dropout,
            lookahead_frames=self.cfg.lookahead_frames,
        )
        self.presence_head = SpeakerPresenceHead(
            self.cfg.emb_dim, self.cfg.spk_emb_dim, self.cfg.num_heads
        )
        # Distillation projection adapter: maps Student time features -> Teacher dim
        self.distill_proj = nn.Linear(self.cfg.emb_dim, self.cfg.teacher_emb_dim)

    def forward_spectral(
        self,
        mix_spec: torch.Tensor,
        pos_emb: torch.Tensor,
        neg_emb: torch.Tensor,
        pos_tokens: torch.Tensor,
        pos_token_mask: torch.Tensor,
        neg_tokens: torch.Tensor,
        neg_token_mask: torch.Tensor,
        cand_embs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """ONNX/CoreML-friendly forward operating directly on STFT [B, 2, F, T] and Voicebook prompts."""
        band_feat = self.band_split(mix_spec)
        shared_feat = band_feat
        tf_feat = band_feat
        for block in self.blocks:
            tf_feat = block(
                tf_feat, pos_emb, neg_emb, pos_tokens, pos_token_mask, neg_tokens, neg_token_mask
            )
        iso_spec, res_spec = self.spectral_head(tf_feat, mix_spec)
        uncond_t = self.presence_time_enc(shared_feat.mean(dim=1))
        presence_logits = self.presence_head(uncond_t.unsqueeze(1), cand_embs)
        return iso_spec, res_spec, presence_logits, tf_feat.mean(dim=1)

    def forward(
        self,
        mixture: torch.Tensor,
        pos_enrolls: torch.Tensor,
        pos_mask: torch.Tensor,
        neg_enrolls: torch.Tensor,
        neg_mask: torch.Tensor,
        cand_enrolls: torch.Tensor | None = None,
    ) -> VoiceLockOutput:
        """End-to-end waveform forward matching VoiceLockTeacher's exact contract."""
        length = mixture.shape[-1]
        mix_spec = self.stft.stft(mixture)
        pos_emb, pos_tokens, pos_tmask = encode_prompt_bank(self.speaker_encoder, pos_enrolls, pos_mask)
        neg_emb, neg_tokens, neg_tmask = encode_prompt_bank(self.speaker_encoder, neg_enrolls, neg_mask)

        if cand_enrolls is not None:
            cand_embs = encode_candidate_embeddings(self.speaker_encoder, cand_enrolls)
        else:
            cand_embs = pos_emb.unsqueeze(1)

        iso_spec, res_spec, presence_logits, time_feat = self.forward_spectral(
            mix_spec, pos_emb, neg_emb, pos_tokens, pos_tmask, neg_tokens, neg_tmask, cand_embs
        )
        return VoiceLockOutput(
            isolated_wav=self.stft.istft(iso_spec, length=length),
            residual_wav=self.stft.istft(res_spec, length=length),
            isolated_spec=iso_spec,
            residual_spec=res_spec,
            presence_logits=presence_logits if cand_enrolls is not None else None,
            tf_features=self.distill_proj(time_feat),
        )


class StudentExportWrapper(nn.Module):
    """Thin ONNX/CoreML export wrapper exposing only tensor-in, tensor-out spectral inference."""

    def __init__(self, student: VoiceLockStudent) -> None:
        super().__init__()
        self.student = student

    def forward(
        self,
        mix_spec: torch.Tensor,
        pos_emb: torch.Tensor,
        neg_emb: torch.Tensor,
        pos_tokens: torch.Tensor,
        pos_token_mask: torch.Tensor,
        neg_tokens: torch.Tensor,
        neg_token_mask: torch.Tensor,
        cand_embs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        iso_spec, res_spec, presence_logits, _ = self.student.forward_spectral(
            mix_spec, pos_emb, neg_emb, pos_tokens, pos_token_mask, neg_tokens, neg_token_mask, cand_embs
        )
        return iso_spec, res_spec, presence_logits
