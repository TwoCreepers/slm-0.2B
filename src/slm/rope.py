"""RoPE：只旋转前 rope_dim 维（其余维直通）。前端/后端用 byte 位置，主层用 patch 位置。"""

from __future__ import annotations

import torch
import torch.nn as nn


class RoPE(nn.Module):
    """对 (B, H, L, head_dim) 的前 rope_dim 维做旋转，其余维直通。"""

    cos: torch.Tensor
    sin: torch.Tensor

    def __init__(self, rope_dim: int, base: float, max_len: int):
        super().__init__()
        assert rope_dim % 2 == 0
        self.rope_dim = rope_dim
        self.base = base
        inv_freq = 1.0 / (base ** (torch.arange(0, rope_dim, 2).float() / rope_dim))
        t = torch.arange(max_len).float()
        freqs = torch.outer(t, inv_freq)  # (max_len, rope_dim//2)
        self.register_buffer("cos", freqs.cos(), persistent=False)
        self.register_buffer("sin", freqs.sin(), persistent=False)

    def forward(self, x: torch.Tensor, positions: torch.Tensor | None = None) -> torch.Tensor:
        # x: (B, H, L, head_dim)
        L = x.shape[2]
        if positions is None:
            positions = torch.arange(L, device=x.device)
        # cos/sin 是 fp32 buffer；跟着 x 走，否则会把 bf16 的 q/k 抬成 fp32
        cos = self.cos[positions].to(x.dtype).view(1, 1, -1, self.rope_dim // 2)
        sin = self.sin[positions].to(x.dtype).view(1, 1, -1, self.rope_dim // 2)
        x_rope = x[..., : self.rope_dim]
        x_pass = x[..., self.rope_dim :]
        x1, x2 = x_rope.chunk(2, dim=-1)
        out_rope = torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
        return torch.cat((out_rope, x_pass), dim=-1)
