"""Graph WaveNet (Wu et al., IJCAI 2019), following the reference implementation
(github.com/nnzhan/Graph-WaveNet, config: gcn_bool, addaptadj, randomadj, doubletransition).

- 8 layers (4 blocks x 2) of gated dilated causal conv (kernel 2, dilations 1,2,1,2,...)
- each layer: diffusion graph conv (order 2) over the 2 fixed supports + 1 learned adjacency
- learned adjacency A_adp = softmax(relu(E1 @ E2)), E1: [N, 10], E2: [10, N]
- skip connections -> 2 x 1x1 conv -> 12 horizons at once

Tensor layout inside the model: [B, C, N, T].
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def nconv(x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """x: [B, C, N, T], a: [N, N] -> sum_v x[..., v, :] * a[v, w]."""
    return torch.einsum("ncvl,vw->ncwl", x, a).contiguous()


class DiffusionConv(nn.Module):
    def __init__(
        self, c_in: int, c_out: int, n_supports: int, order: int = 2, dropout: float = 0.3
    ):
        super().__init__()
        self.order = order
        self.mlp = nn.Conv2d((order * n_supports + 1) * c_in, c_out, 1)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, supports: list[torch.Tensor]) -> torch.Tensor:
        out = [x]
        for a in supports:
            x1 = nconv(x, a)
            out.append(x1)
            for _ in range(2, self.order + 1):
                x1 = nconv(x1, a)
                out.append(x1)
        h = self.mlp(torch.cat(out, dim=1))
        return F.dropout(h, self.dropout, training=self.training)


class GraphWaveNet(nn.Module):
    def __init__(
        self,
        supports: list[torch.Tensor],
        num_nodes: int,
        in_dim: int = 2,
        t_out: int = 12,
        residual_channels: int = 32,
        dilation_channels: int = 32,
        skip_channels: int = 256,
        end_channels: int = 512,
        kernel_size: int = 2,
        blocks: int = 4,
        layers: int = 2,
        adaptive_dim: int = 10,
        dropout: float = 0.3,
    ):
        super().__init__()
        for i, s in enumerate(supports):
            self.register_buffer(f"support_{i}", s)
        self.n_fixed = len(supports)
        self.nodevec1 = nn.Parameter(torch.randn(num_nodes, adaptive_dim))
        self.nodevec2 = nn.Parameter(torch.randn(adaptive_dim, num_nodes))
        n_supports = self.n_fixed + 1

        self.start_conv = nn.Conv2d(in_dim, residual_channels, 1)
        self.filter_convs, self.gate_convs = nn.ModuleList(), nn.ModuleList()
        self.skip_convs, self.gconvs, self.bns = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        self.dilations: list[int] = []
        receptive_field = 1
        for _ in range(blocks):
            d, extra = 1, kernel_size - 1
            for _ in range(layers):
                self.filter_convs.append(
                    nn.Conv2d(residual_channels, dilation_channels, (1, kernel_size), dilation=d)
                )
                self.gate_convs.append(
                    nn.Conv2d(residual_channels, dilation_channels, (1, kernel_size), dilation=d)
                )
                self.skip_convs.append(nn.Conv2d(dilation_channels, skip_channels, 1))
                self.gconvs.append(
                    DiffusionConv(dilation_channels, residual_channels, n_supports, 2, dropout)
                )
                self.bns.append(nn.BatchNorm2d(residual_channels))
                self.dilations.append(d)
                receptive_field += extra
                d *= 2
                extra *= 2
        self.receptive_field = receptive_field
        self.end_conv_1 = nn.Conv2d(skip_channels, end_channels, 1)
        self.end_conv_2 = nn.Conv2d(end_channels, t_out, 1)

    def adaptive_adj(self) -> torch.Tensor:
        return F.softmax(F.relu(self.nodevec1 @ self.nodevec2), dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, T_IN, N, C] -> [B, T_OUT, N] (scaled units)."""
        x = x.permute(0, 3, 2, 1)  # [B, C, N, T]
        if x.shape[-1] < self.receptive_field:
            x = F.pad(x, (self.receptive_field - x.shape[-1], 0))
        x = self.start_conv(x)
        supports = [getattr(self, f"support_{i}") for i in range(self.n_fixed)] + [
            self.adaptive_adj()
        ]
        skip = None
        for i in range(len(self.filter_convs)):
            res = x
            h = torch.tanh(self.filter_convs[i](res)) * torch.sigmoid(self.gate_convs[i](res))
            s = self.skip_convs[i](h)
            skip = s if skip is None else s + skip[..., -s.shape[-1] :]
            x = self.gconvs[i](h, supports)
            x = x + res[..., -x.shape[-1] :]
            x = self.bns[i](x)
        x = F.relu(skip)
        x = F.relu(self.end_conv_1(x))
        x = self.end_conv_2(x)  # [B, T_OUT, N, 1]
        return x.squeeze(-1)
