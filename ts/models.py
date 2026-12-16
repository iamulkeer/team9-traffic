"""LSTM, GRU, Transformer and PatchTST-style forecasters (Part 3).

All four share one interface. Input x [B, L, N, C] (see ts/data.py), output
    speed  [B, H, N]  standardised speed for H = 12 steps ahead
    logit   [B, H, N]  congestion logit (sigmoid -> p_congested)

Every sensor is encoded as its own sequence (weights shared across sensors), then a small
sensor embedding is concatenated so the head can still learn per-sensor behaviour.
"""

from __future__ import annotations

import torch
from torch import nn

KINDS = ("lstm", "gru", "transformer", "patchtst")


def _encoder(d: int, heads: int, layers: int, dropout: float) -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(
        d_model=d,
        nhead=heads,
        dim_feedforward=2 * d,
        dropout=dropout,
        batch_first=True,
        norm_first=True,
    )
    return nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)


class Forecaster(nn.Module):
    def __init__(
        self,
        kind: str,
        n_feat: int,
        n_sensors: int,
        in_len: int = 12,
        horizon: int = 12,
        d: int = 64,
        layers: int = 2,
        heads: int = 4,
        dropout: float = 0.1,
        emb: int = 8,
        patch_len: int = 4,
    ):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
        self._cfg = dict(
            kind=kind, n_feat=n_feat, n_sensors=n_sensors, in_len=in_len, horizon=horizon,
            d=d, layers=layers, heads=heads, dropout=dropout, emb=emb, patch_len=patch_len,
        )  # fmt: skip
        self.kind, self.in_len, self.H, self.N = kind, in_len, horizon, n_sensors
        self.sensor_emb = nn.Embedding(n_sensors, emb)

        if kind in ("lstm", "gru"):
            cls = nn.LSTM if kind == "lstm" else nn.GRU
            self.rnn = cls(
                n_feat, d, layers, batch_first=True, dropout=dropout if layers > 1 else 0.0
            )
            d_out = d
        elif kind == "transformer":
            self.inp = nn.Linear(n_feat, d)
            self.pos = nn.Parameter(torch.randn(1, in_len, d) * 0.02)
            self.enc = _encoder(d, heads, layers, dropout)
            d_out = d
        else:  # patchtst: non-overlapping patches of patch_len steps, all features per patch
            if in_len % patch_len:
                raise ValueError("in_len must be divisible by patch_len")
            self.patch_len = patch_len
            n_patch = in_len // patch_len
            self.inp = nn.Linear(patch_len * n_feat, d)
            self.pos = nn.Parameter(torch.randn(1, n_patch, d) * 0.02)
            self.enc = _encoder(d, heads, layers, dropout)
            d_out = n_patch * d

        self.head = nn.Sequential(
            nn.Linear(d_out + emb, d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d, 2 * horizon),
        )

    def encode(self, seq: torch.Tensor) -> torch.Tensor:
        """seq [B*N, L, C] -> [B*N, d_out]."""
        if self.kind in ("lstm", "gru"):
            _, h = self.rnn(seq)
            h = h[0] if isinstance(h, tuple) else h  # LSTM returns (h, c)
            return h[-1]
        if self.kind == "transformer":
            z = self.enc(self.inp(seq) + self.pos)
            return z.mean(dim=1)
        BN, L, C = seq.shape
        p = self.patch_len
        z = seq.reshape(BN, L // p, p * C)
        z = self.enc(self.inp(z) + self.pos)
        return z.reshape(BN, -1)

    def forward(self, x: torch.Tensor):
        B, L, N, C = x.shape
        if N != self.N:
            raise ValueError(f"model built for {self.N} sensors, got {N}")
        seq = x.permute(0, 2, 1, 3).reshape(B * N, L, C)  # row = b * N + n
        h = self.encode(seq)
        e = self.sensor_emb.weight.repeat(B, 1)  # matches row order b * N + n
        out = self.head(torch.cat([h, e], dim=-1)).view(B, N, 2, self.H)
        speed = out[:, :, 0].transpose(1, 2)
        logit = out[:, :, 1].transpose(1, 2)
        return speed, logit

    def config(self) -> dict:
        return dict(self._cfg)
