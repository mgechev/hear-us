"""VoiceLock-Teacher: Full-capacity WavLM-Large + Band-Split TF-Locoformer TSE model."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from voicelock_ml.config import TeacherConfig
from voicelock_ml.models.band_split import TEACHER_BAND_WIDTHS, BandSplit
from voicelock_ml.models.heads import DualSpectralHead, SpeakerPresenceHead
from voicelock_ml.models.prompt_utils import encode_candidate_embeddings, encode_prompt_bank
from voicelock_ml.models.speaker_encoder import OnDeviceSpeakerEncoder, PretrainedCAMPPlusEncoder
from voicelock_ml.models.stft import ComplexSTFT
from voicelock_ml.models.tf_backbone import AxisAttentionBlock, TFLocoformerBlock
from voicelock_ml.models.wavlm_adapter import WavLMAdapter


@dataclass
class VoiceLockOutput:
    """Structured forward output shared across Teacher and Student models."""

    isolated_wav: torch.Tensor
    residual_wav: torch.Tensor
    isolated_spec: torch.Tensor
    residual_spec: torch.Tensor
    presence_logits: torch.Tensor | None
    tf_features: torch.Tensor


class VoiceLockTeacher(nn.Module):
    """Full-capacity Teacher combining WavLM-Large guidance, multi-prompt TF-Locoformer, and dual heads."""

    def __init__(self, config: TeacherConfig | None = None) -> None:
        super().__init__()
        self.cfg = config or TeacherConfig()
        audio = self.cfg.audio

        self.stft = ComplexSTFT(audio.n_fft, audio.hop_length, audio.win_length)
        self.band_split = BandSplit(TEACHER_BAND_WIDTHS, self.cfg.emb_dim, audio.n_freq_bins)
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
            )
        )
        self.wavlm = (
            WavLMAdapter(
                out_dim=self.cfg.emb_dim,
                model_name=self.cfg.wavlm_model_name,
                freeze=self.cfg.wavlm_freeze,
                lora_rank=self.cfg.wavlm_lora_rank,
                lora_top_layers=self.cfg.wavlm_lora_top_layers,
            )
            if self.cfg.use_wavlm
            else None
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
                    lookahead_frames=None,
                )
                for _ in range(self.cfg.num_blocks)
            ]
        )
        self.spectral_head = DualSpectralHead(TEACHER_BAND_WIDTHS, self.cfg.emb_dim, audio.n_freq_bins)
        self.presence_time_enc = AxisAttentionBlock(
            emb_dim=self.cfg.emb_dim,
            num_heads=self.cfg.num_heads,
            ffn_dim=self.cfg.ffn_dim,
            conv_kernel=self.cfg.conv_kernel,
            dropout=self.cfg.dropout,
        )
        self.presence_head = SpeakerPresenceHead(
            self.cfg.emb_dim, self.cfg.spk_emb_dim, self.cfg.num_heads
        )

    def _run_blocks(
        self,
        feat: torch.Tensor,
        pos_emb: torch.Tensor,
        neg_emb: torch.Tensor,
        pos_tokens: torch.Tensor,
        pos_mask: torch.Tensor,
        neg_tokens: torch.Tensor,
        neg_mask: torch.Tensor,
    ) -> torch.Tensor:
        use_ckpt = self.cfg.gradient_checkpointing and self.training
        for block in self.blocks:
            if use_ckpt:
                feat = checkpoint(
                    block,
                    feat,
                    pos_emb,
                    neg_emb,
                    pos_tokens,
                    pos_mask,
                    neg_tokens,
                    neg_mask,
                    use_reentrant=False,
                )
            else:
                feat = block(feat, pos_emb, neg_emb, pos_tokens, pos_mask, neg_tokens, neg_mask)
        return feat

    def forward(
        self,
        mixture: torch.Tensor,
        pos_enrolls: torch.Tensor,
        pos_mask: torch.Tensor,
        neg_enrolls: torch.Tensor,
        neg_mask: torch.Tensor,
        cand_enrolls: torch.Tensor | None = None,
    ) -> VoiceLockOutput:
        """Isolate selected speakers {P} \\ {N} and score candidate Voicebook contacts."""
        length = mixture.shape[-1]
        mix_spec = self.stft.stft(mixture)  # [B, 2, F, T]
        band_feat = self.band_split(mix_spec)  # [B, K, T, D]

        if self.wavlm is not None:
            wavlm_ctx = self.wavlm(mixture, target_frames=band_feat.shape[2])  # [B, T, D]
            band_feat = band_feat + wavlm_ctx.unsqueeze(1)

        pos_emb, pos_tokens, pos_tmask = encode_prompt_bank(self.speaker_encoder, pos_enrolls, pos_mask)
        neg_emb, neg_tokens, neg_tmask = encode_prompt_bank(self.speaker_encoder, neg_enrolls, neg_mask)

        # Shared encoder features (before conditioning) power fast presence scoring
        shared_feat = band_feat
        tf_feat = self._run_blocks(
            band_feat, pos_emb, neg_emb, pos_tokens, pos_tmask, neg_tokens, neg_tmask
        )

        iso_spec, res_spec = self.spectral_head(tf_feat, mix_spec)
        iso_wav = self.stft.istft(iso_spec, length=length)
        res_wav = self.stft.istft(res_spec, length=length)

        presence_logits = None
        if cand_enrolls is not None:
            cand_embs = encode_candidate_embeddings(self.speaker_encoder, cand_enrolls)
            # Encode unconditioned mixture time stream so ALL active speakers (target + interferers) remain visible
            uncond_t = self.presence_time_enc(shared_feat.mean(dim=1))  # [B, T, D]
            presence_logits = self.presence_head(uncond_t.unsqueeze(1), cand_embs)

        return VoiceLockOutput(
            isolated_wav=iso_wav,
            residual_wav=res_wav,
            isolated_spec=iso_spec,
            residual_spec=res_spec,
            presence_logits=presence_logits,
            tf_features=tf_feat.mean(dim=1),  # [B, T, D] for distillation alignment
        )
