"""Shared multi-speaker prompt encoding and aggregation helpers for Teacher and Student."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from voicelock_ml.models.speaker_encoder import OnDeviceSpeakerEncoder


def encode_prompt_bank(
    encoder: OnDeviceSpeakerEncoder,
    enrolls: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode enrollment bank [B, K, L] with mask [B, K] into mean emb + flat prompt tokens."""
    bsz, n_slots, length = enrolls.shape
    embs, tokens = encoder(enrolls.reshape(bsz * n_slots, length))
    embs = embs.view(bsz, n_slots, -1)
    n_frames = tokens.shape[1]
    tokens = tokens.reshape(bsz, n_slots * n_frames, -1)

    mask_f = mask.float()
    weight = mask_f / mask_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
    mean_emb = (embs * weight.unsqueeze(-1)).sum(dim=1)
    has_any = (mask_f.sum(dim=-1, keepdim=True) > 0.5).float()
    mean_emb = F.normalize(mean_emb, p=2, dim=-1) * has_any

    token_mask = mask_f.unsqueeze(-1).expand(bsz, n_slots, n_frames).reshape(bsz, n_slots * n_frames)
    return mean_emb, tokens, token_mask


def encode_candidate_embeddings(
    encoder: OnDeviceSpeakerEncoder,
    cand_enrolls: torch.Tensor,
) -> torch.Tensor:
    """Encode candidate Voicebook enrollments [B, C, L] into L2 embeddings [B, C, D_spk]."""
    bsz, n_cand, length = cand_enrolls.shape
    embs, _ = encoder(cand_enrolls.reshape(bsz * n_cand, length))
    return embs.view(bsz, n_cand, -1)
