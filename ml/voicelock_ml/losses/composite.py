"""Composite Teacher loss: SI-SDR + MR-STFT + Silence + Residual + Speaker Cosine + Presence."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from voicelock_ml.losses.mr_stft import MultiResolutionComplexSTFTLoss
from voicelock_ml.losses.sisdr import si_sdr_loss, silence_suppression_loss, snr_loss
from voicelock_ml.models.teacher import VoiceLockOutput


class FocalPresenceLoss(nn.Module):
    """Binary cross-entropy with focal modulation for multi-contact speaker presence."""

    def __init__(self, gamma: float = 2.0, pos_weight: float = 1.5) -> None:
        super().__init__()
        self.gamma = gamma
        self.pos_weight = pos_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute scalar focal BCE over [B, C] candidate logits and binary labels."""
        probs = torch.sigmoid(logits.float())
        targets_f = targets.float()
        bce = F.binary_cross_entropy_with_logits(
            logits.float(),
            targets_f,
            pos_weight=torch.tensor(self.pos_weight, device=logits.device),
            reduction="none",
        )
        p_t = probs * targets_f + (1.0 - probs) * (1.0 - targets_f)
        focal = (1.0 - p_t).pow(self.gamma)
        return (focal * bce).mean()


@dataclass(frozen=True)
class LossWeights:
    """Balanced weights for the composite Teacher loss."""

    sisdr: float = 1.0
    mr_stft: float = 2.0
    silence: float = 0.25
    residual: float = 0.20
    speaker_cos: float = 1.0
    presence: float = 1.5
    wavlm_perceptual: float = 0.5


class VoiceLockTeacherLoss(nn.Module):
    """Computes full multi-objective training loss and structured scalar breakdown."""

    def __init__(self, weights: LossWeights | None = None) -> None:
        super().__init__()
        self.w = weights or LossWeights()
        self.mr_stft = MultiResolutionComplexSTFTLoss()
        self.presence = FocalPresenceLoss()

    def forward(
        self,
        output: VoiceLockOutput,
        batch: dict[str, torch.Tensor],
        speaker_encoder: nn.Module | None = None,
        wavlm_adapter: nn.Module | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute total loss and per-term metrics dictionary."""
        target = batch["target"]
        mixture = batch["mixture"]
        present = batch["target_present"].float()  # [B] in {0, 1}
        absent = 1.0 - present
        n_pres = present.sum().clamp_min(1.0)
        n_abs = absent.sum().clamp_min(1.0)

        per_ex_sdr = 0.85 * si_sdr_loss(output.isolated_wav, target) + 0.15 * snr_loss(output.isolated_wav, target)
        sisdr_term = (per_ex_sdr * present).sum() / n_pres
        stft_term = (self.mr_stft(output.isolated_wav, target) * present).sum() / n_pres
        sil_term = (silence_suppression_loss(output.isolated_wav, mixture) * absent).sum() / n_abs

        res_loss = self._residual_loss(output.residual_wav, batch.get("residual"))
        spk_loss = self._speaker_cos_loss(output.isolated_wav, target, present, speaker_encoder)
        pres_loss = self._presence_loss(output.presence_logits, batch.get("cand_labels"))
        perc_loss = self._wavlm_loss(output.isolated_wav, target, present, wavlm_adapter)

        total = (
            self.w.sisdr * sisdr_term
            + self.w.mr_stft * stft_term
            + self.w.silence * sil_term
            + self.w.residual * res_loss
            + self.w.speaker_cos * spk_loss
            + self.w.presence * pres_loss
            + self.w.wavlm_perceptual * perc_loss
        )
        metrics = {
            "loss": float(total.detach().item()),
            "sisdr_loss": float(sisdr_term.detach().item()),
            "mr_stft": float(stft_term.detach().item()),
            "silence": float(sil_term.detach().item()),
            "residual": float(res_loss.detach().item()),
            "spk_cos": float(spk_loss.detach().item()),
            "presence": float(pres_loss.detach().item()),
        }
        return total, metrics

    def _residual_loss(
        self, residual_est: torch.Tensor, residual_tgt: torch.Tensor | None
    ) -> torch.Tensor:
        if residual_tgt is None:
            return residual_est.new_zeros(())
        has_res = (residual_tgt.pow(2).mean(dim=-1) > 1e-6).float()
        if float(has_res.sum().item()) < 0.5:
            return residual_est.new_zeros(())
        return (self.mr_stft(residual_est, residual_tgt) * has_res).sum() / has_res.sum()

    def _speaker_cos_loss(
        self,
        est: torch.Tensor,
        target: torch.Tensor,
        present: torch.Tensor,
        speaker_encoder: nn.Module | None,
    ) -> torch.Tensor:
        if speaker_encoder is None or float(present.sum().item()) < 0.5:
            return est.new_zeros(())
        embed_fn = getattr(speaker_encoder, "embed_frozen", None)
        if callable(embed_fn):
            est_emb = embed_fn(est)
            with torch.no_grad():
                tgt_emb = embed_fn(target)
        else:
            est_emb, _ = speaker_encoder(est)
            with torch.no_grad():
                tgt_emb, _ = speaker_encoder(target)
        cos_dist = 1.0 - F.cosine_similarity(est_emb, tgt_emb, dim=-1)
        return (cos_dist * present).sum() / present.sum().clamp_min(1.0)

    def _presence_loss(
        self, logits: torch.Tensor | None, labels: torch.Tensor | None
    ) -> torch.Tensor:
        if logits is None or labels is None:
            return torch.tensor(0.0, device=logits.device if logits is not None else "cpu")
        return self.presence(logits, labels)

    def _wavlm_loss(
        self,
        est: torch.Tensor,
        target: torch.Tensor,
        present: torch.Tensor,
        wavlm_adapter: nn.Module | None,
    ) -> torch.Tensor:
        if wavlm_adapter is None or float(present.sum().item()) < 0.5:
            return est.new_zeros(())
        with torch.no_grad():
            tgt_feat = wavlm_adapter(target, target_frames=64)
        est_feat = wavlm_adapter(est, target_frames=64)
        per_ex = F.l1_loss(est_feat, tgt_feat, reduction="none").mean(dim=(1, 2))
        return (per_ex * present).sum() / present.sum().clamp_min(1.0)
