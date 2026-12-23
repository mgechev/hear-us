"""Multi-prompt speaker conditioning: Positive {P} cross-attn, Negative {N} suppression, FiLM."""

from __future__ import annotations

import torch
from torch import nn


class _MaskedPromptCrossAttention(nn.Module):
    """Multi-head cross-attention from T-F tokens to a variable-size prompt bank."""

    def __init__(self, emb_dim: int, prompt_dim: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = emb_dim // num_heads
        self.q_proj = nn.Linear(emb_dim, emb_dim)
        self.k_proj = nn.Linear(prompt_dim, emb_dim)
        self.v_proj = nn.Linear(prompt_dim, emb_dim)
        self.out_proj = nn.Linear(emb_dim, emb_dim)

    def forward(
        self,
        query: torch.Tensor,
        prompt_tokens: torch.Tensor,
        prompt_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Attend query [B, N, D] to prompt_tokens [B, P, D_p] with mask [B, P] in {0, 1}."""
        bsz, n_q, dim = query.shape
        n_p = prompt_tokens.shape[1]
        has_any = (prompt_mask.sum(dim=-1, keepdim=True) > 0.5).float()  # [B, 1]

        q = self.q_proj(query).view(bsz, n_q, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(prompt_tokens).view(bsz, n_p, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(prompt_tokens).view(bsz, n_p, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim**-0.5)
        # Keep slot 0 unmasked when row is all-zero to avoid softmax(-inf) -> NaN, then zero output.
        safe_mask = prompt_mask.clone()
        safe_mask[:, 0] = torch.where(has_any[:, 0] > 0.5, safe_mask[:, 0], torch.ones_like(safe_mask[:, 0]))
        attn_bias = (1.0 - safe_mask).view(bsz, 1, 1, n_p) * -1e4
        weights = torch.softmax(scores + attn_bias, dim=-1)
        out = torch.matmul(weights, v).transpose(1, 2).reshape(bsz, n_q, dim)
        return self.out_proj(out) * has_any.unsqueeze(-1)


class MultiPromptConditioner(nn.Module):
    """Injects Positive {P} and Negative {N} speaker prompts via Cross-Attn + FiLM."""

    def __init__(
        self,
        emb_dim: int,
        spk_emb_dim: int,
        prompt_dim: int,
        num_heads: int = 4,
        num_bands: int = 41,
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(emb_dim)
        self.pos_role = nn.Parameter(torch.randn(1, 1, prompt_dim) * 0.02)
        self.neg_role = nn.Parameter(torch.randn(1, 1, prompt_dim) * 0.02)
        self.band_embed = nn.Parameter(torch.randn(1, num_bands, 1, emb_dim) * 0.02)

        self.pos_attn = _MaskedPromptCrossAttention(emb_dim, prompt_dim, num_heads)
        self.neg_attn = _MaskedPromptCrossAttention(emb_dim, prompt_dim, num_heads)
        self.neg_gate = nn.Linear(emb_dim, emb_dim)

        self.spk_proj = nn.Sequential(
            nn.Linear(spk_emb_dim * 2, emb_dim),
            nn.SiLU(),
        )
        self.band_film = nn.Sequential(
            nn.Linear(emb_dim * 2, emb_dim * 2),
            nn.SiLU(),
            nn.Linear(emb_dim * 2, emb_dim * 2),
        )
        nn.init.normal_(self.band_film[-1].weight, std=0.02)
        nn.init.zeros_(self.band_film[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        pos_emb: torch.Tensor,
        neg_emb: torch.Tensor,
        pos_tokens: torch.Tensor,
        pos_token_mask: torch.Tensor,
        neg_tokens: torch.Tensor,
        neg_token_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Condition T-F features [B, K, T, D] on band-specific speaker FiLM and prompt cross-attn."""
        bsz, bands, _time_steps, dim = x.shape
        time_feat = self.norm(x.mean(dim=1))  # [B, T, D]

        pos_delta = self.pos_attn(time_feat, pos_tokens + self.pos_role, pos_token_mask)
        neg_ctx = self.neg_attn(time_feat, neg_tokens + self.neg_role, neg_token_mask)
        suppression = torch.sigmoid(self.neg_gate(neg_ctx))

        spk_vec = self.spk_proj(torch.cat([pos_emb, neg_emb], dim=-1))  # [B, D]
        spk_exp = spk_vec.view(bsz, 1, 1, dim).expand(bsz, bands, 1, dim)
        band_code = self.band_embed[:, :bands, :, :].expand(bsz, bands, 1, dim)
        gamma, beta = self.band_film(torch.cat([spk_exp, band_code], dim=-1)).chunk(2, dim=-1)

        pos_b = pos_delta.unsqueeze(1)
        sup_b = suppression.unsqueeze(1)
        has_neg = (neg_token_mask.sum(dim=-1) > 0.5).float().view(bsz, 1, 1, 1)

        conditioned = x * (1.0 + gamma) + beta + pos_b
        return conditioned * (1.0 - has_neg * 0.5 * sup_b)
