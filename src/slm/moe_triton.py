"""MoE fused triton kernels：分块 grouped gate/up/down（K/N 分块，避免 shared memory 超限）。"""

from __future__ import annotations

from typing import cast

import torch
import triton
import triton.language as tl


@triton.jit
def _gate_up_kernel(
    x_ptr,
    w_gate_ptr,
    w_up_ptr,
    h_ptr,
    offsets_ptr,
    sorted_tok_ptr,
    d: tl.constexpr,
    m: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """每专家一个 program：h = silu(x@w_gate)*(x@w_up)，N 维分块 store。"""
    e = tl.program_id(0)
    start = tl.load(offsets_ptr + e)
    end = tl.load(offsets_ptr + e + 1)
    n = end - start
    if n <= 0:
        return
    for m0 in range(0, n, BLOCK_M):
        offs = start + m0 + tl.arange(0, BLOCK_M)
        mask = offs < end
        tok = tl.load(sorted_tok_ptr + offs, mask=mask, other=0)
        for n0 in range(0, m, BLOCK_N):
            acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for k in range(0, d, BLOCK_K):
                xk = tl.load(
                    x_ptr + tok[:, None] * d + (k + tl.arange(0, BLOCK_K))[None, :], mask=mask[:, None], other=0.0
                )
                wgk = tl.load(
                    w_gate_ptr
                    + e * d * m
                    + (k + tl.arange(0, BLOCK_K))[:, None] * m
                    + (n0 + tl.arange(0, BLOCK_N))[None, :]
                )
                wuk = tl.load(
                    w_up_ptr
                    + e * d * m
                    + (k + tl.arange(0, BLOCK_K))[:, None] * m
                    + (n0 + tl.arange(0, BLOCK_N))[None, :]
                )
                acc_g += tl.dot(xk, wgk)
                acc_u += tl.dot(xk, wuk)
            h = tl.sigmoid(acc_g) * acc_g * acc_u
            tl.store(h_ptr + offs[:, None] * m + (n0 + tl.arange(0, BLOCK_N))[None, :], h, mask=mask[:, None])


@triton.jit
def _down_kernel(
    h_ptr,
    w_down_ptr,
    out_ptr,
    offsets_ptr,
    sorted_tok_ptr,
    sorted_w_ptr,
    m: tl.constexpr,
    d: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """每专家一个 program：o = h@w_down，按权重 scatter 累加。"""
    e = tl.program_id(0)
    start = tl.load(offsets_ptr + e)
    end = tl.load(offsets_ptr + e + 1)
    n = end - start
    if n <= 0:
        return
    for m0 in range(0, n, BLOCK_M):
        offs = start + m0 + tl.arange(0, BLOCK_M)
        mask = offs < end
        tok = tl.load(sorted_tok_ptr + offs, mask=mask, other=0)
        w = tl.load(sorted_w_ptr + offs, mask=mask, other=0.0)
        for n0 in range(0, d, BLOCK_N):
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for k in range(0, m, BLOCK_K):
                hk = tl.load(
                    h_ptr + offs[:, None] * m + (k + tl.arange(0, BLOCK_K))[None, :], mask=mask[:, None], other=0.0
                )
                wdk = tl.load(
                    w_down_ptr
                    + e * m * d
                    + (k + tl.arange(0, BLOCK_K))[:, None] * d
                    + (n0 + tl.arange(0, BLOCK_N))[None, :]
                )
                acc += tl.dot(hk, wdk)
            o = acc * w[:, None]
            tl.atomic_add(out_ptr + tok[:, None] * d + (n0 + tl.arange(0, BLOCK_N))[None, :], o, mask=mask[:, None])


def moe_fused(x, w_gate, w_up, w_down, out, offsets, sorted_tok, sorted_w, d, m, BLOCK=32, BN=64, BK=64):
    E = w_gate.shape[0]
    n_tok = sorted_tok.numel()
    h = torch.empty(n_tok, m, device=x.device, dtype=torch.float32)
    _gate_up_kernel[(E,)](
        x,
        w_gate,
        w_up,
        h,
        offsets,
        sorted_tok,
        d=d,
        m=m,
        BLOCK_M=cast(tl.constexpr, BLOCK),
        BLOCK_N=cast(tl.constexpr, BN),
        BLOCK_K=cast(tl.constexpr, BK),
    )
    _down_kernel[(E,)](
        h,
        w_down,
        out,
        offsets,
        sorted_tok,
        sorted_w,
        m=m,
        d=d,
        BLOCK_M=cast(tl.constexpr, BLOCK),
        BLOCK_N=cast(tl.constexpr, BN),
        BLOCK_K=cast(tl.constexpr, BK),
    )
    return out
