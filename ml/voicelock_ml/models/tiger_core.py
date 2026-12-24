"""Self-contained Apache-2.0 TIGER building blocks compatible with JusperLee/TIGER-speech weights.

Derived from JusperLee/TIGER (Apache-2.0) with ONNX/CoreML-safe pooling and zero external deps.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

TIGER_16K_WIN = 640
TIGER_16K_STRIDE = 160
TIGER_16K_NFREQS = 321
TIGER_16K_BAND_WIDTHS: tuple[int, ...] = (
    (1,) * 40 + (4,) * 10 + (10,) * 8 + (20,) * 8 + (1,)
)


def glob_ln(channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(1, channels, eps=1e-8)


class LayerNormalization4D(nn.Module):
    """4D channel/frequency LayerNorm matching JusperLee/TIGER checkpoint tensors."""

    def __init__(self, input_dimension: tuple[int, int], eps: float = 1e-5) -> None:
        super().__init__()
        param_size = [1, input_dimension[0], 1, input_dimension[1]]
        self.dim = (1, 3) if param_size[-1] > 1 else (1,)
        self.gamma = nn.Parameter(torch.ones(*param_size, dtype=torch.float32))
        self.beta = nn.Parameter(torch.zeros(*param_size, dtype=torch.float32))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mu = x.mean(dim=self.dim, keepdim=True)
        std = torch.sqrt(x.var(dim=self.dim, unbiased=False, keepdim=True) + self.eps)
        return ((x - mu) / std) * self.gamma + self.beta


class ConvNormAct(nn.Module):
    """1D Conv + GlobalLN + PReLU."""

    def __init__(self, n_in: int, n_out: int, k_size: int, stride: int = 1, groups: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv1d(n_in, n_out, k_size, stride=stride, padding=(k_size - 1) // 2, groups=groups)
        self.norm = glob_ln(n_out)
        self.act = nn.PReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class ConvNorm(nn.Module):
    """1D Conv + GlobalLN."""

    def __init__(
        self, n_in: int, n_out: int, k_size: int, stride: int = 1, groups: int = 1, bias: bool = True
    ) -> None:
        super().__init__()
        self.conv = nn.Conv1d(
            n_in, n_out, k_size, stride=stride, padding=(k_size - 1) // 2, groups=groups, bias=bias
        )
        self.norm = glob_ln(n_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.conv(x))


class DilatedConvNorm(nn.Module):
    """Dilated/strided 1D Conv + GlobalLN."""

    def __init__(self, n_in: int, n_out: int, k_size: int, stride: int = 1, d: int = 1, groups: int = 1) -> None:
        super().__init__()
        pad = ((k_size - 1) // 2) * d
        self.conv = nn.Conv1d(n_in, n_out, k_size, stride=stride, dilation=d, padding=pad, groups=groups)
        self.norm = glob_ln(n_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.conv(x))


class Mlp1D(nn.Module):
    """TIGER global-scale depthwise-conv MLP."""

    def __init__(self, in_features: int, hidden_size: int, drop: float = 0.05) -> None:
        super().__init__()
        self.fc1 = ConvNorm(in_features, hidden_size, 1, bias=False)
        self.dwconv = nn.Conv1d(hidden_size, hidden_size, 5, 1, 2, bias=True, groups=hidden_size)
        self.act = nn.ReLU()
        self.fc2 = ConvNorm(hidden_size, in_features, 1, bias=False)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop(self.act(self.dwconv(self.fc1(x))))
        return self.drop(self.fc2(x))


class InjectionMultiSum(nn.Module):
    """Multi-scale local/global gated fusion block from TIGER."""

    def __init__(self, inp: int, oup: int, kernel: int = 1) -> None:
        super().__init__()
        groups = inp if inp == oup else 1
        self.local_embedding = ConvNorm(inp, oup, kernel, groups=groups, bias=False)
        self.global_embedding = ConvNorm(inp, oup, kernel, groups=groups, bias=False)
        self.global_act = ConvNorm(inp, oup, kernel, groups=groups, bias=False)
        self.act = nn.Sigmoid()

    def forward(self, x_l: torch.Tensor, x_g: torch.Tensor) -> torch.Tensor:
        t_len = x_l.shape[-1]
        local_feat = self.local_embedding(x_l)
        sig_act = F.interpolate(self.act(self.global_act(x_g)), size=t_len, mode="nearest")
        global_feat = F.interpolate(self.global_embedding(x_g), size=t_len, mode="nearest")
        return local_feat * sig_act + global_feat


class UConvBlock(nn.Module):
    """Multi-scale pyramid U-Conv block (ONNX/CoreML-safe interpolation instead of adaptive_avg_pool1d)."""

    def __init__(self, out_channels: int = 128, in_channels: int = 256, upsampling_depth: int = 5) -> None:
        super().__init__()
        self.proj_1x1 = ConvNormAct(out_channels, in_channels, 1, stride=1, groups=1)
        self.depth = upsampling_depth
        self.spp_dw = nn.ModuleList(
            [DilatedConvNorm(in_channels, in_channels, k_size=5, stride=1, groups=in_channels)]
            + [
                DilatedConvNorm(in_channels, in_channels, k_size=5, stride=2, groups=in_channels)
                for _ in range(1, upsampling_depth)
            ]
        )
        self.loc_glo_fus = nn.ModuleList([InjectionMultiSum(in_channels, in_channels) for _ in range(upsampling_depth)])
        self.res_conv = nn.Conv1d(in_channels, out_channels, 1)
        self.globalatt = Mlp1D(in_channels, in_channels, drop=0.05)
        self.last_layer = nn.ModuleList([InjectionMultiSum(in_channels, in_channels, 5) for _ in range(upsampling_depth - 1)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        output = [self.spp_dw[0](self.proj_1x1(x))]
        for k in range(1, self.depth):
            output.append(self.spp_dw[k](output[-1]))

        target_len = output[-1].shape[-1]
        global_f = output[-1]
        for fea in output[:-1]:
            global_f = global_f + F.interpolate(fea, size=target_len, mode="linear", align_corners=False)
        global_f = self.globalatt(global_f)

        x_fused = [self.loc_glo_fus[idx](output[idx], global_f) for idx in range(self.depth)]
        expanded = x_fused[-2]
        for i in range(self.depth - 2, -1, -1):
            src = x_fused[i - 1] if i == self.depth - 2 else expanded
            expanded = self.last_layer[i](x_fused[i], src)
        return self.res_conv(expanded) + residual


class ATTConvActNorm(nn.Module):
    """2D 1x1 Conv + PReLU + LayerNormalization4D matching TIGER MultiHeadSelfAttention2D."""

    def __init__(self, in_chan: int, out_chan: int, n_freqs: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_chan, out_chan, kernel_size=1, bias=True)
        self.act = nn.PReLU()
        self.norm = LayerNormalization4D((out_chan, n_freqs))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.act(self.conv(x)))


class MultiHeadSelfAttention2D(nn.Module):
    """TIGER 2D multi-head self-attention along frequency or time."""

    def __init__(self, in_chan: int = 128, n_freqs: int = 1, n_head: int = 4, hid_chan: int = 4, dim: int = 4) -> None:
        super().__init__()
        self.in_chan = in_chan
        self.n_head = n_head
        self.dim = dim
        self.Queries = nn.ModuleList([ATTConvActNorm(in_chan, hid_chan, n_freqs) for _ in range(n_head)])
        self.Keys = nn.ModuleList([ATTConvActNorm(in_chan, hid_chan, n_freqs) for _ in range(n_head)])
        self.Values = nn.ModuleList([ATTConvActNorm(in_chan, in_chan // n_head, n_freqs) for _ in range(n_head)])
        self.attn_concat_proj = ATTConvActNorm(in_chan, in_chan, n_freqs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.dim == 4:
            x = x.transpose(-2, -1).contiguous()
        bsz, _, time, freq = x.shape
        residual = x

        q = torch.cat([mod(x) for mod in self.Queries], dim=0).transpose(1, 2).flatten(start_dim=2)
        k = torch.cat([mod(x) for mod in self.Keys], dim=0).transpose(1, 2).flatten(start_dim=2)
        v_raw = torch.cat([mod(x) for mod in self.Values], dim=0).transpose(1, 2)
        v_shape = v_raw.shape
        v = v_raw.flatten(start_dim=2)

        scale = float(q.shape[-1]) ** -0.5
        attn = F.softmax(torch.matmul(q, k.transpose(1, 2)) * scale, dim=2)
        v = torch.matmul(attn, v).reshape(v_shape).transpose(1, 2)
        head_c = v.shape[1]
        out = v.reshape(self.n_head, bsz, head_c, time, freq).transpose(0, 1).contiguous()
        out = self.attn_concat_proj(out.reshape(bsz, self.n_head * head_c, time, freq)) + residual
        return out.transpose(-2, -1).contiguous() if self.dim == 4 else out


class TIGERBlock(nn.Module):
    """Single Frequency + Time TIGER processing block (initializable from pretrained separator)."""

    def __init__(self, out_channels: int = 128, in_channels: int = 256, upsampling_depth: int = 5) -> None:
        super().__init__()
        self.freq_path = nn.ModuleList(
            [
                UConvBlock(out_channels, in_channels, upsampling_depth),
                MultiHeadSelfAttention2D(out_channels, 1, n_head=4, hid_chan=4, dim=4),
                LayerNormalization4D((out_channels, 1)),
            ]
        )
        self.frame_path = nn.ModuleList(
            [
                UConvBlock(out_channels, in_channels, upsampling_depth),
                MultiHeadSelfAttention2D(out_channels, 1, n_head=4, hid_chan=4, dim=4),
                LayerNormalization4D((out_channels, 1)),
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Process [B, N, nband, T] along frequency then time."""
        bsz, chan, nband, time = x.shape
        xf = x.permute(0, 3, 1, 2).contiguous().reshape(bsz * time, chan, nband)
        xf = self.freq_path[0](xf).reshape(bsz, time, chan, nband).permute(0, 2, 1, 3).contiguous()
        xf = self.freq_path[2](self.freq_path[1](xf)).permute(0, 1, 3, 2).contiguous()
        x = xf + x

        xt = x.permute(0, 2, 1, 3).contiguous().reshape(bsz * nband, chan, time)
        xt = self.frame_path[0](xt).reshape(bsz, nband, chan, time).permute(0, 2, 1, 3).contiguous()
        xt = self.frame_path[2](self.frame_path[1](xt))
        return xt + x
