"""统一注意力：softmax-free（silu 门控）+ GQA + 滑窗/下采样/上采样/主层四种变体。

通用公式：out = (silu(q·kᵀ)·a_h / N_t)·v
  - ① 输入 x 先 RMSNorm（带 gain）；② 投影 qkv；③ q/k 再 RMSNorm（无 gain），q 按头乘 s_h。
  - a_h：按头可学习标量；N_t：掩码后有效 key 数（均值化）。
四种变体只改 q/k 生成方式与 mask：滑窗（因果 window）/下采样（4→1）/上采样（1→4）/主层（稠密因果，分组解耦投影）。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .norm import RMSNorm, rms_norm_no_gain


def silu_attn(q, k, v, a_h, mask):
    """核心：q:(B,H,Lq,D), k/v:(B,H,Lk,D), a_h:(H,), mask:(Lq,Lk) bool。"""
    scores = torch.einsum("bhqd,bhkd->bhqk", q, k)
    scores = F.silu(scores) * a_h.view(1, -1, 1, 1)
    scores = scores.masked_fill(~mask, 0.0)
    n_t = mask.sum(-1, dtype=scores.dtype).clamp(min=1.0)  # (Lq,)
    return torch.einsum("bhqk,bhkd->bhqd", scores / n_t.view(1, 1, -1, 1), v)


def silu_attn_window(q, k, v, a_h, window: int, chunk: int = 1024):
    """因果滑窗版 silu 注意力：按 query 分块，只算窗口内的 key。

    与 silu_attn(q, k, v, a_h, causal_mask(L, L, window)) 数值等价，
    但显存从 O(B·H·L²) 降到 O(B·H·chunk·(chunk+window))，长序列下不会构造 LxL 稠密矩阵。
    """
    B, H, Lq, _ = q.shape
    out = torch.empty_like(q)
    a = a_h.view(1, -1, 1, 1)
    for start in range(0, Lq, chunk):
        end = min(start + chunk, Lq)
        k_start = max(0, start - window + 1)  # 因果：query i 只看 [i-window+1, i]
        qc = q[:, :, start:end]
        kc = k[:, :, k_start:end]
        vc = v[:, :, k_start:end]
        i_idx = torch.arange(start, end, device=q.device)[:, None]
        j_idx = torch.arange(k_start, end, device=q.device)[None, :]
        m = (j_idx <= i_idx) & (i_idx - j_idx < window)
        scores = torch.einsum("bhqd,bhkd->bhqk", qc, kc)
        scores = F.silu(scores) * a
        scores = scores.masked_fill(~m, 0.0)
        n_t = m.sum(-1, dtype=scores.dtype).clamp(min=1.0)
        out[:, :, start:end] = torch.einsum("bhqk,bhkd->bhqd", scores / n_t.view(1, 1, -1, 1), vc)
    return out


def causal_mask(Lq, Lk, window=None, device="cpu"):
    j = torch.arange(Lk, device=device)
    i = torch.arange(Lq, device=device)[:, None]
    m = j <= i
    if window is not None:
        m = m & (i - j < window)
    return m


def group_mask(Lq, Lk, factor, device="cpu"):
    """分组 mask（下采样）：mask[i,j] = (j//factor == i)。每行 factor 个 key。"""
    return torch.arange(Lq, device=device)[:, None] == (torch.arange(Lk, device=device) // factor)[None, :]


def group_mask_expand(Lq, Lk, factor, device="cpu"):
    """分组 mask（上采样）：mask[i,j] = (i//factor == j)。每行恰 1 个 key。

    与下采样方向相反：factor 个相邻 query 共享同一个 key。
    """
    return (torch.arange(Lq, device=device) // factor)[:, None] == torch.arange(Lk, device=device)[None, :]


class QKVNormParams(nn.Module):
    """a_h（按头标量）与 s_h（q 按头缩放）。"""

    def __init__(self, n_heads: int, head_dim: int):
        super().__init__()
        self.a_h = nn.Parameter(torch.ones(n_heads))
        self.s_h = nn.Parameter(torch.full((n_heads,), head_dim**-0.5))

    def norm_q(self, q):
        return rms_norm_no_gain(q) * self.s_h.view(1, -1, 1, 1)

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
        self.norm = RMSNorm(d)
        self.wq = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(n_groups)])
        self.wk = nn.ModuleList([nn.Linear(d, kv_dim, bias=False) for _ in range(n_groups)])
        self.wv = nn.ModuleList([nn.Linear(d, kv_dim, bias=False) for _ in range(n_groups)])
        self.wo = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(n_groups)])
        self.qk = QKVNormParams(cfg.n_heads, self.head_dim)

    def forward(self, x, group_idx, rope=None, positions=None):
        B, L, _ = x.shape
        xn = self.norm(x)
        q = self.wq[group_idx](xn).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk[group_idx](xn).view(B, L, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv[group_idx](xn).view(B, L, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q = self.qk.norm_q(q)
        k = self.qk.norm_k(k)
        if rope is not None:
            q = rope(q, positions)
            k = rope(k, positions)
        k = k.repeat_interleave(self.n_rep, dim=1)
        v = v.repeat_interleave(self.n_rep, dim=1)
        mask = causal_mask(L, L, device=x.device)
        out = silu_attn(q, k, v, self.qk.a_h, mask)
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
        self.norm = RMSNorm(d)
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, kv_dim, bias=False)
        self.wv = nn.Linear(d, kv_dim, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        self.qk = QKVNormParams(cfg.n_heads, self.head_dim)

    def forward(self, x, rope=None, positions=None):
        B, L, _ = x.shape
        xn = self.norm(x)
        q = self.wq(xn).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(xn).view(B, L, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(xn).view(B, L, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q = self.qk.norm_q(q)
        k = self.qk.norm_k(k)
        if rope is not None:
            q = rope(q, positions)
            k = rope(k, positions)
        k = k.repeat_interleave(self.n_rep, dim=1)
        v = v.repeat_interleave(self.n_rep, dim=1)
        if self.window is None:
            out = silu_attn(q, k, v, self.qk.a_h, causal_mask(L, L, device=x.device))
        else:
            out = silu_attn_window(q, k, v, self.qk.a_h, self.window)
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
        self.norm = RMSNorm(d)
        self.wq = nn.Linear(f * d, d, bias=False)
        self.wk = nn.Linear(d, kv_dim, bias=False)
        self.wv = nn.Linear(d, kv_dim, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        self.qk = QKVNormParams(cfg.n_heads, self.head_dim)

    def forward(self, x):
        B, L, d = x.shape
        f = self.f
        G = L // f
        xn = self.norm(x)
        xg = xn.view(B, G, f * d)
        q = self.wq(xg).view(B, G, self.n_heads, self.head_dim).transpose(1, 2)  # (B,H,G,D)
        k = self.wk(xn).view(B, L, self.n_kv_heads, self.head_dim).transpose(1, 2)  # (B,Hk,L,D)
        v = self.wv(xn).view(B, L, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q = self.qk.norm_q(q)
        k = self.qk.norm_k(k)
        k = k.repeat_interleave(self.n_rep, dim=1)
        v = v.repeat_interleave(self.n_rep, dim=1)
        mask = group_mask(G, L, f, device=x.device)
        out = silu_attn(q, k, v, self.qk.a_h, mask)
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
        self.norm = RMSNorm(d)
        self.wq = nn.Linear(d, f * d, bias=False)
        self.wk = nn.Linear(d, kv_dim, bias=False)
        self.wv = nn.Linear(d, kv_dim, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        self.qk = QKVNormParams(cfg.n_heads, self.head_dim)

    def forward(self, x):
        B, G, d = x.shape
        f = self.f
        xn = self.norm(x)
        q = self.wq(xn).view(B, G, f, self.n_heads, self.head_dim)
        q = q.permute(0, 3, 1, 2, 4).reshape(B, self.n_heads, G * f, self.head_dim)  # (B,H,G*f,D)
        k = self.wk(xn).view(B, G, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(xn).view(B, G, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q = self.qk.norm_q(q)
        k = self.qk.norm_k(k)
        k = k.repeat_interleave(self.n_rep, dim=1)
        v = v.repeat_interleave(self.n_rep, dim=1)
        mask = group_mask_expand(G * f, G, f, device=x.device)
        out = silu_attn(q, k, v, self.qk.a_h, mask)
        out = out.transpose(1, 2).reshape(B, G * f, d)
        return self.wo(out)
