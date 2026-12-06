"""融合 silu 注意力：优先走 Triton 单 kernel，条件不满足时回退到逐算子实现。"""

from __future__ import annotations

import torch

from .attn_triton import silu_attn_fused


def can_fuse(q: torch.Tensor) -> bool:
    """融合 kernel 只支持 CUDA + head_dim=160（128+32 两块 2 的幂）。"""
    return q.is_cuda and q.shape[-1] == 160 and q.shape[-2] > 0


def _match_dtype(q, k, v):
    """q/k/v 统一到 v 的 dtype（Norm/RoPE 可能把它们抬成 fp32）。"""
    dt = v.dtype
    if q.dtype != dt:
        q = q.to(dt)
    if k.dtype != dt:
        k = k.to(dt)
    return q, k, v


def attn_dense(q, k, v):
    """稠密因果注意力。"""
    from .attention import causal_mask, silu_attn

    q, k, v = _match_dtype(q, k, v)
    if can_fuse(q):
        return silu_attn_fused(q, k, v, None)
    return silu_attn(q, k, v, causal_mask(q.shape[2], q.shape[2], device=q.device))


def attn_window(q, k, v, window: int):
    """因果滑窗注意力。"""
    from .attention import silu_attn_window

    q, k, v = _match_dtype(q, k, v)
    if can_fuse(q):
        return silu_attn_fused(q, k, v, window)
    return silu_attn_window(q, k, v, window)
