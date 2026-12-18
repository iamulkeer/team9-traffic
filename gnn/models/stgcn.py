"""STGCN (Yu, Yin, Zhu, IJCAI 2018), Chebyshev graph convolution variant.

Architecture as in the paper: two ST-Conv blocks (temporal gated conv -> spatial Cheb conv ->
temporal gated conv, channels 64-16-64, Kt=3, Ks=3) and an output block.
Change vs. the paper: the output layer emits all 12 horizons at once (the paper predicts one
step per model), so STGCN and Graph WaveNet are trained and evaluated the same way.

Tensor layout inside the model: [B, C, T, N].
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalGLU(nn.Module):
    """Causal 1-D conv over time with GLU gate and residual: (P + x_res) * sigmoid(Q)."""

    def __init__(self, c_in: int, c_out: int, kt: int):
        super().__init__()
        self.kt = kt
        self.conv = nn.Conv2d(c_in, 2 * c_out, kernel_size=(kt, 1))
        self.align = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B, C, T, N] -> [B, C', T-kt+1, N]
        res = self.align(x)[:, :, self.kt - 1 :, :]
        p, q = self.conv(x).chunk(2, dim=1)
        return (p + res) * torch.sigmoid(q)


class ChebGraphConv(nn.Module):
    """Spectral graph conv with K Chebyshev polynomials of the scaled Laplacian, plus residual."""

    def __init__(self, c_in: int, c_out: int, cheb: torch.Tensor):
        super().__init__()
        self.register_buffer("cheb", cheb)  # [K, N, N]
        k = cheb.shape[0]
        self.weight = nn.Parameter(torch.empty(k, c_in, c_out))
        self.bias = nn.Parameter(torch.zeros(c_out))
        self.align = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()
        nn.init.xavier_uniform_(self.weight.view(k * c_in, c_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B, C, T, N]
        # T_k(L) x for every k: [B, K, C, T, N]
        xk = torch.einsum("kmn,bctn->bkctm", self.cheb, x)
        out = torch.einsum("bkctn,kcd->bdtn", xk, self.weight) + self.bias[None, :, None, None]
        return out + self.align(x)


class STConvBlock(nn.Module):
    def __init__(
        self,
        c_in: int,
        channels: tuple[int, int, int],
        kt: int,
        cheb: torch.Tensor,
        num_nodes: int,
        dropout: float,
    ):
        super().__init__()
        c_t, c_s, c_o = channels
        self.t1 = TemporalGLU(c_in, c_t, kt)
        self.s = ChebGraphConv(c_t, c_s, cheb)
        self.t2 = TemporalGLU(c_s, c_o, kt)
        self.norm = nn.LayerNorm([num_nodes, c_o])
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.t1(x)
        x = F.relu(self.s(x))
        x = self.t2(x)
        x = self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)  # norm over (N, C)
        return self.drop(x)


class STGCN(nn.Module):
    def __init__(
        self,
        cheb: torch.Tensor,
        in_dim: int = 2,
        t_in: int = 12,
        t_out: int = 12,
        kt: int = 3,
        blocks: tuple[tuple[int, int, int], ...] = ((64, 16, 64), (64, 16, 64)),
        end_channels: int = 128,
        dropout: float = 0.3,
    ):
        super().__init__()
        n = cheb.shape[-1]
        layers, c = [], in_dim
        for ch in blocks:
            layers.append(STConvBlock(c, ch, kt, cheb, n, dropout))
            c = ch[-1]
        self.blocks = nn.ModuleList(layers)
        t_left = t_in - len(blocks) * 2 * (kt - 1)
        assert t_left >= 1, "input too short for this many blocks"
        # output block: temporal conv over the remaining steps -> LayerNorm -> 2 FC layers -> 12 horizons
        self.out_t = TemporalGLU(c, end_channels, t_left)
        self.out_norm = nn.LayerNorm([n, end_channels])
        self.fc1 = nn.Conv2d(end_channels, end_channels, 1)
        self.fc2 = nn.Conv2d(end_channels, t_out, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, T_IN, N, C] -> [B, T_OUT, N] (scaled units)."""
        x = x.permute(0, 3, 1, 2)  # [B, C, T, N]
        for blk in self.blocks:
            x = blk(x)
        x = self.out_t(x)  # [B, C, 1, N]
        x = self.out_norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        x = self.fc2(F.relu(self.fc1(x)))  # [B, T_OUT, 1, N]
        return x.squeeze(2)
