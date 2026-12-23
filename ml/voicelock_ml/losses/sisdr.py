"""Scale-Invariant SDR (SI-SDR) and target-absent energy-suppression losses."""

from __future__ import annotations

import torch

EPS = 1e-8


def si_sdr(est: torch.Tensor, target: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    """Compute per-example SI-SDR in dB for [B, L] waveforms (higher is better)."""
    est_zm = est.float() - est.float().mean(dim=-1, keepdim=True)
    tgt_zm = target.float() - target.float().mean(dim=-1, keepdim=True)

    dot = (est_zm * tgt_zm).sum(dim=-1, keepdim=True)
    tgt_energy = (tgt_zm * tgt_zm).sum(dim=-1, keepdim=True).clamp_min(eps)
    proj = (dot / tgt_energy) * tgt_zm
    noise = est_zm - proj

    ratio = (proj.pow(2).sum(dim=-1) + eps) / (noise.pow(2).sum(dim=-1) + eps)
    return 10.0 * torch.log10(ratio.clamp_min(eps))


def si_sdr_loss(est: torch.Tensor, target: torch.Tensor, clamp_db: float = 30.0) -> torch.Tensor:
    """Negative SI-SDR loss per example [B], clamped at -clamp_db to stabilize easy clips."""
    return -torch.clamp(si_sdr(est, target), max=clamp_db)


def silence_suppression_loss(
    est: torch.Tensor,
    mixture: torch.Tensor,
    floor_db: float = -40.0,
    eps: float = EPS,
) -> torch.Tensor:
    """Energy-suppression loss (dB) for target-absent (k=0) mixtures [B]; lower is quieter."""
    est_energy = est.float().pow(2).mean(dim=-1)
    mix_energy = mixture.float().pow(2).mean(dim=-1).clamp_min(eps)
    rel_db = 10.0 * torch.log10((est_energy + eps) / mix_energy)
    # Stop pushing once suppression exceeds floor_db to avoid gradient domination
    return torch.clamp(rel_db, min=floor_db) - floor_db
