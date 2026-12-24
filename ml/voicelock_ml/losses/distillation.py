"""Knowledge distillation loss: Teacher soft targets + ground truth + hidden MSE + logits KL."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from voicelock_ml.losses.composite import FocalPresenceLoss
from voicelock_ml.losses.mr_stft import MultiResolutionComplexSTFTLoss
from voicelock_ml.losses.sisdr import si_sdr_loss, silence_suppression_loss, snr_loss
from voicelock_ml.models.teacher import VoiceLockOutput


class VoiceLockDistillationLoss(nn.Module):
    """Distills frozen VoiceLock-Teacher into compact VoiceLock-Student."""

    def __init__(
        self,
        alpha_gt: float = 0.5,
        feat_weight: float = 1.0,
        presence_kl_weight: float = 1.0,
        temperature: float = 2.0,
    ) -> None:
        super().__init__()
        self.alpha_gt = alpha_gt
        self.feat_weight = feat_weight
        self.presence_kl_weight = presence_kl_weight
        self.temperature = temperature
        self.mr_stft = MultiResolutionComplexSTFTLoss()
        self.presence_bce = FocalPresenceLoss()

    def _waveform_term(
        self,
        student_wav: torch.Tensor,
        ref_wav: torch.Tensor,
        present: torch.Tensor,
    ) -> torch.Tensor:
        n_pres = present.sum().clamp_min(1.0)
        sdr_t = ((0.7 * si_sdr_loss(student_wav, ref_wav) + 0.3 * snr_loss(student_wav, ref_wav)) * present).sum() / n_pres
        stft_t = (self.mr_stft(student_wav, ref_wav) * present).sum() / n_pres
        return sdr_t + 2.0 * stft_t

    def _presence_distill(
        self,
        s_logits: torch.Tensor | None,
        t_logits: torch.Tensor | None,
        labels: torch.Tensor | None,
    ) -> torch.Tensor:
        if s_logits is None:
            return torch.tensor(0.0)
        loss = s_logits.new_zeros(())
        if labels is not None:
            loss = loss + self.presence_bce(s_logits, labels)
        if t_logits is not None:
            t = self.temperature
            s_prob = torch.sigmoid(s_logits.float() / t).clamp(1e-6, 1.0 - 1e-6)
            t_prob = torch.sigmoid(t_logits.detach().float() / t).clamp(1e-6, 1.0 - 1e-6)
            kl = (
                t_prob * torch.log(t_prob / s_prob)
                + (1.0 - t_prob) * torch.log((1.0 - t_prob) / (1.0 - s_prob))
            ).mean() * (t * t)
            loss = loss + self.presence_kl_weight * kl
        return loss

    def forward(
        self,
        student_out: VoiceLockOutput,
        teacher_out: VoiceLockOutput,
        batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute total distillation loss and scalar breakdown dictionary."""
        present = batch["target_present"].float()
        absent = 1.0 - present
        n_abs = absent.sum().clamp_min(1.0)

        gt_loss = self._waveform_term(student_out.isolated_wav, batch["target"], present)
        kd_loss = self._waveform_term(
            student_out.isolated_wav, teacher_out.isolated_wav.detach(), present
        )
        wav_loss = self.alpha_gt * gt_loss + (1.0 - self.alpha_gt) * kd_loss

        sil_loss = (
            silence_suppression_loss(student_out.isolated_wav, batch["mixture"]) * absent
        ).sum() / n_abs
        res_loss = self.mr_stft(
            student_out.residual_wav, teacher_out.residual_wav.detach()
        ).mean()

        t_feat = teacher_out.tf_features.detach()
        s_feat = student_out.tf_features
        if t_feat.shape[1] != s_feat.shape[1]:
            t_feat = F.interpolate(
                t_feat.transpose(1, 2), size=s_feat.shape[1], mode="linear", align_corners=False
            ).transpose(1, 2)
        feat_loss = F.mse_loss(s_feat, t_feat)
        pres_loss = self._presence_distill(
            student_out.presence_logits, teacher_out.presence_logits, batch.get("cand_labels")
        )

        total = (
            wav_loss
            + 0.25 * sil_loss
            + 0.20 * res_loss
            + self.feat_weight * feat_loss
            + 1.5 * pres_loss
        )
        return total, {
            "loss": float(total.detach().item()),
            "gt_wav": float(gt_loss.detach().item()),
            "kd_wav": float(kd_loss.detach().item()),
            "feat_mse": float(feat_loss.detach().item()),
            "presence": float(pres_loss.detach().item()),
        }
