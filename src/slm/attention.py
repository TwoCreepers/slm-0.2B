"""统一注意力：softmax-free（silu 门控）+ GQA + 滑窗/下采样/上采样/主层四种变体。

通用公式：out = (silu(q·kᵀ)·a_h / N_t)·v
  - a_h：按头可学习标量；N_t：掩码后有效 key 数（均值化）。
  - q/k 二次 RMSNorm（无 gain），q 按头乘 s_h。
四种变体只改 q/k 生成方式与 mask：
  - 滑窗：因果 window=8，GQA 4/2，RoPE；
  - 下采样：4 token -> 1 query（Wq=Linear(4d,d)），组内非因果 N_t=4，无 RoPE；
  - 上采样：1 token -> 4 query（Wq=Linear(d,4d)），单 K N_t=1，无 RoPE；
  - 主层：稠密 patch 因果，GQA 4/2，投影按循环分组解耦，RoPE。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .norm import rms_norm_no_gain


def silu_attn(q, k, v, a_h, mask):
    """核心：q:(B,H,Lq,D), k/v:(B,H,Lk,D), a_h:(H,), mask:(Lq,Lk) bool。"""
    scores = torch.einsum("bhqd,bhkd->bhqk", q, k)
    scores = F.silu(scores) * a_h.view(1, -1, 1, 1)
    scores = scores.masked_fill(~mask, 0.0)
    n_t = mask.sum(-1, dtype=scores.dtype).clamp(min=1.0)  # (Lq,)
    return torch.einsum("bhqk,bhkd->bhqd", scores / n_t.view(1, 1, -1, 1), v)


def causal_mask(Lq, Lk, window=None, device="cpu"):
    """因果 mask (Lq,Lk)。window 非 None 时加滑窗限制。"""
    j = torch.arange(Lk, device=device)
    i = torch.arange(Lq, device=device)[:, None]
    m = j <= i
    if window is not None:
        m = m & (i - j < window)
    return m


def group_mask(Lq, Lk, factor, device="cpu"):
    """下采样/上采样共享的分组 mask：mask[i,j] = (j//factor == i)。"""
    return torch.arange(Lq, device=device)[:, None] == (torch.arange(Lk, device=device) // factor)[None, :]


class QKVNormParams(nn.Module):
    """a_h（按头标量）与 s_h（q 按头缩放）。"""

    def __init__(self, n_heads: int, head_dim: int):
        super().__init__()
        self.n_heads = n_heads
        self.a_h = nn.Parameter(torch.ones(n_heads))
        self.s_h = nn.Parameter(torch.full((n_heads,), head_dim ** -0.5))

    def norm_q(self, q):
        q = rms_norm_no_gain(q)
        return q * self.s_h.view(1, -1, 1, 1)

    @staticmethod
    def norm_k(k):
        return rms_norm_no_gain(k)


class MainAttention(nn.Module):
    """主层：GQA 4/2，稠密 patch 因果，投影按循环分组解耦，RoPE。"""

    def __init__(self, cfg, n_groups: int):
        super().__init__()
        d = cfg.d_model
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = d // cfg.n_heads
        kv_dim = cfg.n_kv_heads * self.head_dim
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.wq = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(n_groups)])
        self.wk = nn.ModuleList([nn.Linear(d, kv_dim, bias=False) for _ in range(n_groups)])
        self.wv = nn.ModuleList([nn.Linear(d, kv_dim, bias=False) for _ in range(n_groups)])
        self.wo = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(n_groups)])
        self.norm = QKVNormParams(cfg.n_heads, self.head_dim)

    def forward(self, x, group_idx, rope=None, positions=None):
        B, L, _ = x.shape
        xn = rms_norm_no_gain(x)
        q = self.wq[group_idx](xn).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk[group_idx](xn).view(B, L, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv[group_idx](xn).view(B, L, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q = self.norm.norm_q(q)
        k = self.norm.norm_k(k)
        if rope is not None:
            q = rope(q, positions)
            k = rope(k, positions)
        k = k.repeat_interleave(self.n_rep, dim=1)
        v = v.repeat_interleave(self.n_rep, dim=1)
        mask = causal_mask(L, L, device=x.device)
        out = silu_attn(q, k, v, self.norm.a_h, mask)
        out = out.transpose(1, 2).reshape(B, L, -1)
        return self.wo[group_idx](out)


class SlidingWindowAttention(nn.Module):
    """前端/后端：因果 window 滑窗，GQA 4/2，RoPE（单套投影）。"""

    def __init__(self, cfg):
        super().__init__()
        d = cfg.d_model
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = d // cfg.n_heads
        kv_dim = cfg.n_kv_heads * self.head_dim
        self.window = cfg.swa_window
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, kv_dim, bias=False)
        self.wv = nn.Linear(d, kv_dim, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        self.norm = QKVNormParams(cfg.n_heads, self.head_dim)

    def forward(self, x, rope=None, positions=None):
        B, L, _ = x.shape
        xn = rms_norm_no_gain(x)
        q = self.wq(xn).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(xn).view(B, L, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(xn).view(B, L, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q = self.norm.norm_q(q)
        k = self.norm.norm_k(k)
        if rope is not None:
            q = rope(q, positions)
            k = rope(k, positions)
        k = k.repeat_interleave(self.n_rep, dim=1)
        v = v.repeat_interleave(self.n_rep, dim=1)
        mask = causal_mask(L, L, self.window, device=x.device)
        out = silu_attn(q, k, v, self.norm.a_h, mask)
        out = out.transpose(1, 2).reshape(B, L, -1)
        return self.wo(out)


class DownsampleAttention(nn.Module):
    """4 token -> 1 token。Wq=Linear(4d,d)，组内非因果（N_t=4），无 RoPE。"""

    def __init__(self, cfg):
        super().__init__()
        d = cfg.d_model
        f = cfg.down_factor
        self.f = f
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = d // cfg.n_heads
        kv_dim = cfg.n_kv_heads * self.head_dim
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.wq = nn.Linear(f * d, d, bias=False)
        self.wk = nn.Linear(d, kv_dim, bias=False)
        self.wv = nn.Linear(d, kv_dim, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        self.norm = QKVNormParams(cfg.n_heads, self.head_dim)

    def forward(self, x):
        B, L, d = x.shape
        f = self.f
        G = L // f
        xn = rms_norm_no_gain(x)
        xg = xn.view(B, G, f * d)
        q = self.wq(xg).view(B, G, self.n_heads, self.head_dim).transpose(1, 2)  # (B,H,G,D)
        k = self.wk(xn).view(B, L, self.n_kv_heads, self.head_dim).transpose(1, 2)  # (B,Hk,L,D)
        v = self.wv(xn).view(B, L, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q = self.norm.norm_q(q)
        k = self.norm.norm_k(k)
        k = k.repeat_interleave(self.n_rep, dim=1)  # (B,H,L,D)
        v = v.repeat_interleave(self.n_rep, dim=1)
        mask = group_mask(G, L, f, device=x.device)  # (G,L)
        out = silu_attn(q, k, v, self.norm.a_h, mask)  # (B,H,G,D)
        out = out.transpose(1, 2).reshape(B, G, d)
        return self.wo(out)


class UpsampleAttention(nn.Module):
    """1 token -> 4 token。Wq=Linear(d,4d)，单 K（N_t=1），无 RoPE。"""

    def __init__(self, cfg):
        super().__init__()
        d = cfg.d_model
        f = cfg.down_factor
        self.f = f
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = d // cfg.n_heads
        kv_dim = cfg.n_kv_heads * self.head_dim
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.wq = nn.Linear(d, f * d, bias=False)
        self.wk = nn.Linear(d, kv_dim, bias=False)
        self.wv = nn.Linear(d, kv_dim, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        self.norm = QKVNormParams(cfg.n_heads, self.head_dim)

    def forward(self, x):
        # x: (B, G, d)，G 个 patch token
        B, G, d = x.shape
        f = self.f
        xn = rms_norm_no_gain(x)
        q = self.wq(xn).view(B, G, f, self.n_heads, self.head_dim)
        q = q.permute(0, 3, 1, 2, 4).reshape(B, self.n_heads, G * f, self.head_dim)  # (B,H,G*f,D)
        k = self.wk(xn).view(B, G, self.n_kv_heads, self.head_dim).transpose(1, 2)  # (B,Hk,G,D)
        v = self.wv(xn).view(B, G, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q = self.norm.norm_q(q)
        k = self.norm.norm_k(k)
        k = k.repeat_interleave(self.n_rep, dim=1)  # (B,H,G,D)
        v = v.repeat_interleave(self.n_rep, dim=1)
        mask = group_mask(G * f, G, f, device=x.device)  # (G*f, G)
        out = silu_attn(q, k, v, self.norm.a_h, mask)  # (B,H,G*f,D)
        out = out.transpose(1, 2).reshape(B, G * f, d)
        return self.wo(out)
