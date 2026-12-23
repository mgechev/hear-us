"""TF-Locoformer Time-Frequency backbone with RoPE, Conv-SwiGLU, and optional causal lookahead."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from voicelock_ml.models.conditioning import MultiPromptConditioner


class RMSNorm(nn.Module):
    """Root-mean-square layer normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


def _apply_rope(x: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embeddings to [B, H, N, D_h] (pure tensor ops, ONNX-safe)."""
    seq_len = x.shape[2]
    head_dim = x.shape[3]
    half = head_dim // 2
    device = x.device
    dtype = x.dtype

    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=device).to(torch.float32) / float(half)))
    pos = torch.arange(seq_len, device=device).to(torch.float32)
    freqs = pos.unsqueeze(1) * inv_freq.unsqueeze(0)  # [N, half]
    cos = torch.cos(freqs).to(dtype).view(1, 1, seq_len, half)
    sin = torch.sin(freqs).to(dtype).view(1, 1, seq_len, half)

    x1 = x[..., :half]
    x2 = x[..., half : half * 2]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class ConvSwiGLU(nn.Module):
    """Local depthwise-conv + SwiGLU FFN from TF-Locoformer."""

    def __init__(self, emb_dim: int, ffn_dim: int, kernel_size: int = 4, causal: bool = False) -> None:
        super().__init__()
        self.causal = causal
        self.kernel_size = kernel_size
        self.in_proj = nn.Linear(emb_dim, ffn_dim * 2)
        self.dw_conv = nn.Conv1d(
            ffn_dim, ffn_dim, kernel_size=kernel_size, groups=ffn_dim, padding=0
        )
        self.out_proj = nn.Linear(ffn_dim, emb_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Process [N_batch, L, D] sequence with local convolutional gating."""
        u, v = self.in_proj(x).chunk(2, dim=-1)
        gated = F.silu(u) * v  # [N_batch, L, ffn_dim]
        seq = gated.transpose(1, 2)
        pad_total = self.kernel_size - 1
        pad_left = pad_total if self.causal else pad_total // 2
        pad_right = 0 if self.causal else pad_total - pad_left
        seq = self.dw_conv(F.pad(seq, (pad_left, pad_right))).transpose(1, 2)
        return self.out_proj(seq)


class AxisAttentionBlock(nn.Module):
    """Single-axis RMSNorm -> RoPE Multi-Head Attention -> RMSNorm -> ConvSwiGLU block."""

    def __init__(
        self,
        emb_dim: int,
        num_heads: int,
        ffn_dim: int,
        conv_kernel: int = 4,
        dropout: float = 0.0,
        lookahead_frames: int | None = None,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = emb_dim // num_heads
        self.lookahead_frames = lookahead_frames
        self.norm1 = RMSNorm(emb_dim)
        self.qkv = nn.Linear(emb_dim, emb_dim * 3)
        self.proj = nn.Linear(emb_dim, emb_dim)
        self.drop = nn.Dropout(dropout)
        self.norm2 = RMSNorm(emb_dim)
        self.ffn = ConvSwiGLU(
            emb_dim, ffn_dim, kernel_size=conv_kernel, causal=(lookahead_frames is not None)
        )

    def _build_lookahead_mask(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        assert self.lookahead_frames is not None
        idx = torch.arange(seq_len, device=device)
        # Allow attending to j <= i + lookahead_frames
        blocked = idx.unsqueeze(0) > (idx.unsqueeze(1) + self.lookahead_frames)
        mask = torch.zeros((seq_len, seq_len), device=device, dtype=dtype)
        return mask.masked_fill(blocked, -1e4).view(1, 1, seq_len, seq_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Transform [N_batch, L, D] along one axis (Frequency or Time)."""
        nb, seq_len, dim = x.shape
        qkv = self.qkv(self.norm1(x)).view(nb, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = _apply_rope(q.transpose(1, 2))
        k = _apply_rope(k.transpose(1, 2))
        v = v.transpose(1, 2)

        attn_mask = (
            self._build_lookahead_mask(seq_len, x.device, q.dtype)
            if self.lookahead_frames is not None
            else None
        )
        attn_out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.drop.p if self.training else 0.0
        )
        attn_out = attn_out.transpose(1, 2).reshape(nb, seq_len, dim)
        x = x + self.drop(self.proj(attn_out))
        return x + self.drop(self.ffn(self.norm2(x)))


class TFLocoformerBlock(nn.Module):
    """Alternating Frequency-axis + Time-axis TF-Locoformer block with Multi-Prompt Conditioning."""

    def __init__(
        self,
        emb_dim: int,
        spk_emb_dim: int,
        prompt_dim: int,
        num_heads: int = 4,
        ffn_dim: int = 256,
        conv_kernel: int = 4,
        dropout: float = 0.0,
        lookahead_frames: int | None = None,
        num_bands: int = 41,
    ) -> None:
        super().__init__()
        self.conditioner = MultiPromptConditioner(
            emb_dim, spk_emb_dim, prompt_dim, num_heads, num_bands=num_bands
        )
        self.freq_block = AxisAttentionBlock(
            emb_dim, num_heads, ffn_dim, conv_kernel=conv_kernel, dropout=dropout
        )
        self.time_block = AxisAttentionBlock(
            emb_dim,
            num_heads,
            ffn_dim,
            conv_kernel=conv_kernel,
            dropout=dropout,
            lookahead_frames=lookahead_frames,
        )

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
        """Process [B, K, T, D] through conditioning, F-axis modeling, and T-axis modeling."""
        x = self.conditioner(x, pos_emb, neg_emb, pos_tokens, pos_token_mask, neg_tokens, neg_token_mask)
        bsz, bands, time_steps, dim = x.shape

        # Frequency axis: [B*T, K, D]
        xf = x.permute(0, 2, 1, 3).reshape(bsz * time_steps, bands, dim)
        xf = self.freq_block(xf).view(bsz, time_steps, bands, dim).permute(0, 2, 1, 3)

        # Time axis: [B*K, T, D]
        xt = xf.reshape(bsz * bands, time_steps, dim)
        xt = self.time_block(xt).view(bsz, bands, time_steps, dim)
        return xt
