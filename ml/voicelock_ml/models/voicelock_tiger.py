"""VoiceLock-TIGER: Warm-started Apache-2.0 TIGER + USEF Per-Band Cross-Attn + WeSpeaker CAM++."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from voicelock_ml.models.heads import SpeakerPresenceHead
from voicelock_ml.models.speaker_encoder import OnDeviceSpeakerEncoder, PretrainedCAMPPlusEncoder
from voicelock_ml.models.stft import ComplexSTFT
from voicelock_ml.models.teacher import VoiceLockOutput
from voicelock_ml.models.tf_backbone import AxisAttentionBlock
from voicelock_ml.models.tiger_core import (
    TIGER_16K_BAND_WIDTHS,
    TIGER_16K_NFREQS,
    TIGER_16K_STRIDE,
    TIGER_16K_WIN,
    TIGERBlock,
)
from voicelock_ml.models.wavlm_adapter import WavLMAdapter


@dataclass(frozen=True)
class VoiceLockTIGERConfig:
    """Configuration for warm-started VoiceLock-TIGER Teacher and Student models."""

    num_blocks: int = 6
    feature_dim: int = 128
    in_channels: int = 256
    upsampling_depth: int = 5
    spk_emb_dim: int = 256
    usef_enroll_frames: int = 24
    use_wavlm: bool = False
    wavlm_lora_rank: int = 0
    use_pretrained_campp: bool = True
    pretrained_tiger_repo: str | None = "JusperLee/TIGER-speech"
    gradient_checkpointing: bool = False
    teacher_emb_dim: int = 128


class USEFPerBandConditioner(nn.Module):
    """Per-band USEF enrollment spectrogram cross-attention + CAM++ Band-Specific FiLM."""

    def __init__(self, feature_dim: int = 128, spk_emb_dim: int = 256, num_bands: int = 67) -> None:
        super().__init__()
        self.num_heads = 4
        self.head_dim = feature_dim // 4
        self.q_proj = nn.Linear(feature_dim, feature_dim)
        self.k_proj = nn.Linear(feature_dim, feature_dim)
        self.v_proj = nn.Linear(feature_dim, feature_dim)
        self.pos_out = nn.Linear(feature_dim, feature_dim)
        self.neg_out = nn.Linear(feature_dim, feature_dim)
        self.band_code = nn.Parameter(torch.randn(1, num_bands, feature_dim) * 0.02)
        self.spk_proj = nn.Sequential(nn.Linear(spk_emb_dim * 2, feature_dim), nn.SiLU())
        self.band_film = nn.Sequential(
            nn.Linear(feature_dim * 2, feature_dim * 2),
            nn.SiLU(),
            nn.Linear(feature_dim * 2, feature_dim * 2),
        )
        # Small-scale residual projections so step 0 stays near pretrained TIGER while passing immediate gradients!
        nn.init.normal_(self.pos_out.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.pos_out.bias)
        nn.init.normal_(self.neg_out.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.neg_out.bias)
        nn.init.normal_(self.band_film[-1].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.band_film[-1].bias)

    def _per_band_attend(
        self,
        mix_bn: torch.Tensor,
        enr_bn: torch.Tensor,
        enr_mask: torch.Tensor,
        out_proj: nn.Linear,
    ) -> torch.Tensor:
        # mix_bn: [B, nband, N, T_m], enr_bn: [B, nband, N, T_e], enr_mask: [B, T_e]
        bsz, nband, dim, t_m = mix_bn.shape
        t_e = enr_bn.shape[-1]
        has_any = (enr_mask.sum(dim=-1, keepdim=True) > 0.5).float()  # [B, 1]
        safe_mask = enr_mask.clone()
        safe_mask[:, 0] = torch.where(has_any[:, 0] > 0.5, safe_mask[:, 0], torch.ones_like(safe_mask[:, 0]))

        q = self.q_proj(mix_bn.permute(0, 1, 3, 2)).reshape(bsz * nband, t_m, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(enr_bn.permute(0, 1, 3, 2)).reshape(bsz * nband, t_e, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(enr_bn.permute(0, 1, 3, 2)).reshape(bsz * nband, t_e, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim**-0.5)
        bias = (1.0 - safe_mask).unsqueeze(1).expand(bsz, nband, t_e).reshape(bsz * nband, 1, 1, t_e) * -1e4
        attn = torch.softmax(scores + bias, dim=-1)
        ctx = torch.matmul(attn, v).transpose(1, 2).reshape(bsz, nband, t_m, dim)
        out = out_proj(ctx).permute(0, 1, 3, 2)  # [B, nband, N, T_m]
        return out * has_any.view(bsz, 1, 1, 1)

    def forward(
        self,
        mix_bn: torch.Tensor,
        pos_bn: torch.Tensor,
        pos_tmask: torch.Tensor,
        neg_bn: torch.Tensor,
        neg_tmask: torch.Tensor,
        pos_emb: torch.Tensor,
        neg_emb: torch.Tensor,
    ) -> torch.Tensor:
        """Apply USEF per-band Pos/Neg cross-attention + CAM++ Band-Specific FiLM to [B, nband, N, T]."""
        bsz, nband, dim, _ = mix_bn.shape
        pos_delta = self._per_band_attend(mix_bn, pos_bn, pos_tmask, self.pos_out)
        neg_delta = self._per_band_attend(mix_bn, neg_bn, neg_tmask, self.neg_out)

        spk_vec = self.spk_proj(torch.cat([pos_emb, neg_emb], dim=-1)).unsqueeze(1).expand(bsz, nband, dim)
        band_c = self.band_code[:, :nband, :].expand(bsz, nband, dim)
        gamma, beta = self.band_film(torch.cat([spk_vec, band_c], dim=-1)).chunk(2, dim=-1)
        gamma = gamma.unsqueeze(-1)  # [B, nband, N, 1]
        beta = beta.unsqueeze(-1)
        return mix_bn * (1.0 + gamma) + beta + pos_delta - neg_delta


class VoiceLockTIGER(nn.Module):
    """Pretrained TIGER-speech backbone adapted for multi-prompt Target Speaker Extraction."""

    def __init__(self, config: VoiceLockTIGERConfig | None = None) -> None:
        super().__init__()
        self.cfg = config or VoiceLockTIGERConfig()
        self.band_widths = TIGER_16K_BAND_WIDTHS
        self.nband = len(self.band_widths)
        self.stft = ComplexSTFT(TIGER_16K_WIN, TIGER_16K_STRIDE, TIGER_16K_WIN)

        # Exact TIGER-speech BN & mask module names so pretrained safetensors load 1-to-1!
        self.BN = nn.ModuleList(
            [
                nn.Sequential(
                    nn.GroupNorm(1, bw * 2, eps=torch.finfo(torch.float32).eps),
                    nn.Conv1d(bw * 2, self.cfg.feature_dim, 1),
                )
                for bw in self.band_widths
            ]
        )
        self.blocks = nn.ModuleList(
            [
                TIGERBlock(self.cfg.feature_dim, self.cfg.in_channels, self.cfg.upsampling_depth)
                for _ in range(self.cfg.num_blocks)
            ]
        )
        self.concat_blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(self.cfg.feature_dim, self.cfg.feature_dim, 1, 1, groups=self.cfg.feature_dim),
                    nn.PReLU(),
                )
                for _ in range(max(0, self.cfg.num_blocks - 1))
            ]
        )
        self.conditioners = nn.ModuleList(
            [
                USEFPerBandConditioner(self.cfg.feature_dim, self.cfg.spk_emb_dim, self.nband)
                for _ in range(self.cfg.num_blocks)
            ]
        )
        self.mask = nn.ModuleList(
            [
                nn.Sequential(
                    nn.PReLU(),
                    nn.Conv1d(self.cfg.feature_dim, bw * 4 * 2, 1, groups=2),
                )
                for bw in self.band_widths
            ]
        )

        self.speaker_encoder = (
            PretrainedCAMPPlusEncoder(emb_dim=self.cfg.spk_emb_dim, prompt_dim=self.cfg.feature_dim, prompt_frames=16)
            if self.cfg.use_pretrained_campp
            else OnDeviceSpeakerEncoder(emb_dim=self.cfg.spk_emb_dim, prompt_dim=self.cfg.feature_dim, prompt_frames=16)
        )
        self.wavlm = (
            WavLMAdapter(
                out_dim=self.cfg.feature_dim,
                freeze=True,
                lora_rank=self.cfg.wavlm_lora_rank,
            )
            if self.cfg.use_wavlm
            else None
        )
        self.presence_time_enc = AxisAttentionBlock(self.cfg.feature_dim, num_heads=4, ffn_dim=256)
        self.presence_head = SpeakerPresenceHead(self.cfg.feature_dim, self.cfg.spk_emb_dim, num_heads=4)
        self.distill_proj = nn.Linear(self.cfg.feature_dim, self.cfg.teacher_emb_dim)

        if self.cfg.pretrained_tiger_repo:
            self.load_pretrained_tiger(self.cfg.pretrained_tiger_repo)

    def load_pretrained_tiger(self, repo_id: str) -> tuple[int, int]:
        """Load Apache-2.0 JusperLee/TIGER-speech weights into BN, unrolled blocks, and mask heads."""
        from huggingface_hub import hf_hub_download
        import safetensors.torch as st

        weights_path = hf_hub_download(repo_id, "model.safetensors")
        src = st.load_file(weights_path)
        dst = self.state_dict()
        loaded = 0

        for key, val in src.items():
            if key in dst and dst[key].shape == val.shape:
                dst[key].copy_(val)
                loaded += 1
            elif key.startswith("separator.freq_path.") or key.startswith("separator.frame_path."):
                suffix = key[len("separator.") :]
                for b_idx in range(self.cfg.num_blocks):
                    tkey = f"blocks.{b_idx}.{suffix}"
                    if tkey in dst and dst[tkey].shape == val.shape:
                        dst[tkey].copy_(val)
                        loaded += 1
            elif key.startswith("separator.concat_block."):
                suffix = key[len("separator.concat_block.") :]
                for c_idx in range(len(self.concat_blocks)):
                    tkey = f"concat_blocks.{c_idx}.{suffix}"
                    if tkey in dst and dst[tkey].shape == val.shape:
                        dst[tkey].copy_(val)
                        loaded += 1

        self.load_state_dict(dst, strict=True)
        return loaded, len(src)

    def encode_bands(self, spec_ri: torch.Tensor) -> torch.Tensor:
        """Split complex STFT [B, 2, 321, T] into 67 psychoacoustic band features [B, 67, D, T]."""
        bsz, _, _, t_len = spec_ri.shape
        out = []
        offset = 0
        for bw, bn in zip(self.band_widths, self.BN):
            sub = spec_ri[:, :, offset : offset + bw, :].contiguous().reshape(bsz, bw * 2, t_len)
            out.append(bn(sub))
            offset += bw
        return torch.stack(out, dim=1)

    def _encode_enroll_bank(
        self, enrolls: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode [B, K, L] enrollments into CAM++ mean emb + compact 67-band USEF spectrograms."""
        bsz, n_slots, length = enrolls.shape
        flat = enrolls.reshape(bsz * n_slots, length)
        embs, _ = self.speaker_encoder(flat)
        embs = embs.reshape(bsz, n_slots, -1)

        mask_f = mask.float()
        w = mask_f / mask_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
        mean_emb = F.normalize((embs * w.unsqueeze(-1)).sum(dim=1), p=2, dim=-1)
        has_any = (mask_f.sum(dim=-1, keepdim=True) > 0.5).float()
        mean_emb = mean_emb * has_any

        # Shared pretrained 67-band STFT front-end for USEF per-band cross-attention!
        enr_spec = self.stft.stft(flat)  # [B*K, 2, 321, T_e]
        enr_bn = self.encode_bands(enr_spec)  # [B*K, 67, D, T_e]
        t_p = self.cfg.usef_enroll_frames
        enr_bn = F.interpolate(
            enr_bn.reshape(bsz * n_slots * self.nband, self.cfg.feature_dim, -1),
            size=t_p,
            mode="linear",
            align_corners=False,
        ).reshape(bsz, n_slots, self.nband, self.cfg.feature_dim, t_p)
        # Concatenate slots along time: [B, 67, D, K*T_p]
        enr_cat = enr_bn.permute(0, 2, 3, 1, 4).contiguous().reshape(bsz, self.nband, self.cfg.feature_dim, n_slots * t_p)
        tmask = mask_f.unsqueeze(-1).expand(bsz, n_slots, t_p).reshape(bsz, n_slots * t_p)
        return mean_emb, enr_cat, tmask

    def decode_masks(self, feat: torch.Tensor, mix_spec_ri: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode unconstrained complex masks for Slot 0 (target) & Slot 1 (residual speech)."""
        bsz, _, _, t_len = feat.shape
        iso_bands, res_bands = [], []
        offset = 0
        for idx, (bw, head) in enumerate(zip(self.band_widths, self.mask)):
            # Keep tensor rank <= 5 for CoreML MIL compatibility: [B, 2(gate), 4(RI*K), bw, T]
            raw = head(feat[:, idx]).reshape(bsz, 2, 4, bw, t_len)
            gated = raw[:, 0] * torch.sigmoid(raw[:, 1])
            mr0, mr1, mi0, mi1 = gated[:, 0], gated[:, 1], gated[:, 2], gated[:, 3]
            mix_r = mix_spec_ri[:, 0, offset : offset + bw, :]
            mix_i = mix_spec_ri[:, 1, offset : offset + bw, :]

            # Slot 0 = isolated target, Slot 1 = residual speech (unconstrained for denoising + k=0 silence!)
            iso_r = mix_r * mr0 - mix_i * mi0
            iso_i = mix_r * mi0 + mix_i * mr0
            res_r = mix_r * mr1 - mix_i * mi1
            res_i = mix_r * mi1 + mix_i * mr1
            iso_bands.append(torch.stack([iso_r, iso_i], dim=1))
            res_bands.append(torch.stack([res_r, res_i], dim=1))
            offset += bw
        return torch.cat(iso_bands, dim=2), torch.cat(res_bands, dim=2)

    def forward_spectral(
        self,
        mix_spec: torch.Tensor,
        pos_emb: torch.Tensor,
        neg_emb: torch.Tensor,
        pos_bn: torch.Tensor,
        pos_tmask: torch.Tensor,
        neg_bn: torch.Tensor,
        neg_tmask: torch.Tensor,
        cand_embs: torch.Tensor,
        wavlm_ctx: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """ONNX/CoreML-friendly spectral forward from precomputed STFT and prompt banks."""
        band_feat = self.encode_bands(mix_spec)  # [B, 67, D, T]
        if wavlm_ctx is not None:
            band_feat = band_feat + wavlm_ctx.transpose(1, 2).unsqueeze(1)

        shared_feat = band_feat
        mix_init = band_feat.permute(0, 2, 1, 3).contiguous()  # [B, D, 67, T]
        x = band_feat  # [B, 67, D, T]

        for idx, (cond, block) in enumerate(zip(self.conditioners, self.blocks)):
            x = cond(x, pos_bn, pos_tmask, neg_bn, neg_tmask, pos_emb, neg_emb)
            x_perm = x.permute(0, 2, 1, 3).contiguous()  # [B, D, 67, T]
            if idx > 0:
                x_perm = self.concat_blocks[idx - 1](mix_init + x_perm)
            if self.cfg.gradient_checkpointing and self.training:
                x_perm = checkpoint(block, x_perm, use_reentrant=False)
            else:
                x_perm = block(x_perm)
            x = x_perm.permute(0, 2, 1, 3).contiguous()  # [B, 67, D, T]

        iso_spec, res_spec = self.decode_masks(x, mix_spec)
        # Unconditioned mixture time representation for all-speaker Presence Head
        uncond_t = self.presence_time_enc(shared_feat.mean(dim=1).transpose(1, 2))  # [B, T, D]
        presence_logits = self.presence_head(uncond_t.unsqueeze(1), cand_embs)
        time_feat = x.mean(dim=1).transpose(1, 2)  # [B, T, D]
        return iso_spec, res_spec, presence_logits, time_feat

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
        mix_spec = self.stft.stft(mixture)  # [B, 2, 321, T]
        wavlm_ctx = self.wavlm(mixture, target_frames=mix_spec.shape[-1]) if self.wavlm is not None else None

        pos_emb, pos_bn, pos_tmask = self._encode_enroll_bank(pos_enrolls, pos_mask)
        neg_emb, neg_bn, neg_tmask = self._encode_enroll_bank(neg_enrolls, neg_mask)

        if cand_enrolls is not None:
            bsz, n_c, l_c = cand_enrolls.shape
            cand_embs, _ = self.speaker_encoder(cand_enrolls.reshape(bsz * n_c, l_c))
            cand_embs = cand_embs.reshape(bsz, n_c, -1)
        else:
            cand_embs = pos_emb.unsqueeze(1)

        iso_spec, res_spec, presence_logits, time_feat = self.forward_spectral(
            mix_spec, pos_emb, neg_emb, pos_bn, pos_tmask, neg_bn, neg_tmask, cand_embs, wavlm_ctx
        )
        return VoiceLockOutput(
            isolated_wav=self.stft.istft(iso_spec, length=length),
            residual_wav=self.stft.istft(res_spec, length=length),
            isolated_spec=iso_spec,
            residual_spec=res_spec,
            presence_logits=presence_logits if cand_enrolls is not None else None,
            tf_features=self.distill_proj(time_feat),
        )


class TIGERStudentExportWrapper(nn.Module):
    """ONNX/CoreML export wrapper for VoiceLock-TIGER Student."""

    def __init__(self, model: VoiceLockTIGER) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        mix_spec: torch.Tensor,
        pos_emb: torch.Tensor,
        neg_emb: torch.Tensor,
        pos_bn: torch.Tensor,
        pos_tmask: torch.Tensor,
        neg_bn: torch.Tensor,
        neg_tmask: torch.Tensor,
        cand_embs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        iso_spec, res_spec, presence_logits, _ = self.model.forward_spectral(
            mix_spec, pos_emb, neg_emb, pos_bn, pos_tmask, neg_bn, neg_tmask, cand_embs
        )
        return iso_spec, res_spec, presence_logits
