"""融合 silu 注意力的 Triton 实现（前向 + 反向）。

公式：out_i = (1/n_i) * sum_{j in win(i)} silu(q_i·k_j) * v_j
  - win(i) = [max(0, i-WINDOW+1), i]，WINDOW 取 L 即稠密因果。
  - n_i = min(i+1, WINDOW)，解析可得，无需 mask.sum。
把 qk 分数、silu、掩码、归一化、加权求和合成一次 launch，省掉逐算子的调度开销。

head_dim=160 不是 2 的幂，拆分 128 + 32 两块各自 tl.dot，避免 padding 浪费。
"""

from __future__ import annotations

from typing import Any, cast

import torch
import triton
import triton.language as tl


@triton.jit
def _silu_attn_fwd(
    Q, K, V, OUT,
    L, H,
    sqb, sqh, sql,
    skb, skh, skl,
    svb, svh, svl,
    sob, soh, sol,
    WINDOW: tl.constexpr,
    D1: tl.constexpr,
    D2: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < L
    d1 = tl.arange(0, D1)
    d2 = D1 + tl.arange(0, D2)
    qbase = Q + b * sqb + h * sqh + offs_m[:, None] * sql
    q1 = tl.load(qbase + d1[None, :], mask=mask_m[:, None], other=0.0)
    q2 = tl.load(qbase + d2[None, :], mask=mask_m[:, None], other=0.0)
    acc1 = tl.zeros((BLOCK_M, D1), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_M, D2), dtype=tl.float32)
    lo = tl.maximum(pid_m * BLOCK_M - WINDOW + 1, 0)
    hi = tl.minimum((pid_m + 1) * BLOCK_M, L)
    for start_n in range(lo, hi, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < L
        kbase = K + b * skb + h * skh + offs_n[:, None] * skl
        k1 = tl.load(kbase + d1[None, :], mask=mask_n[:, None], other=0.0)
        k2 = tl.load(kbase + d2[None, :], mask=mask_n[:, None], other=0.0)
        s = tl.dot(q1, tl.trans(k1)) + tl.dot(q2, tl.trans(k2))
        s = s * tl.sigmoid(s)
        m = (offs_n[None, :] <= offs_m[:, None]) & (offs_m[:, None] - offs_n[None, :] < WINDOW)
        s = tl.where(m, s, 0.0)
        vbase = V + b * svb + h * svh + offs_n[:, None] * svl
        v1 = tl.load(vbase + d1[None, :], mask=mask_n[:, None], other=0.0)
        v2 = tl.load(vbase + d2[None, :], mask=mask_n[:, None], other=0.0)
        sb = s.to(v1.dtype)
        acc1 += tl.dot(sb, v1)
        acc2 += tl.dot(sb, v2)
    n_t = tl.minimum(offs_m + 1, WINDOW).to(tl.float32)
    obase = OUT + b * sob + h * soh + offs_m[:, None] * sol
    tl.store(obase + d1[None, :], (acc1 / n_t[:, None]).to(OUT.dtype.element_ty), mask=mask_m[:, None])
    tl.store(obase + d2[None, :], (acc2 / n_t[:, None]).to(OUT.dtype.element_ty), mask=mask_m[:, None])


@triton.jit
def _silu_attn_bwd_dq(
    Q, K, V, DO, DQ,
    L, H,
    sqb, sqh, sql,
    skb, skh, skl,
    svb, svh, svl,
    sdb, sdh, sdl,
    sdbk, sdhk, sdlk,
    WINDOW: tl.constexpr,
    D1: tl.constexpr,
    D2: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < L
    d1 = tl.arange(0, D1)
    d2 = D1 + tl.arange(0, D2)
    qbase = Q + b * sqb + h * sqh + offs_m[:, None] * sql
    q1 = tl.load(qbase + d1[None, :], mask=mask_m[:, None], other=0.0)
    q2 = tl.load(qbase + d2[None, :], mask=mask_m[:, None], other=0.0)
    dobase = DO + b * sdb + h * sdh + offs_m[:, None] * sdl
    do1 = tl.load(dobase + d1[None, :], mask=mask_m[:, None], other=0.0)
    do2 = tl.load(dobase + d2[None, :], mask=mask_m[:, None], other=0.0)
    acc1 = tl.zeros((BLOCK_M, D1), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_M, D2), dtype=tl.float32)
    n_t = tl.minimum(offs_m + 1, WINDOW).to(tl.float32)
    lo = tl.maximum(pid_m * BLOCK_M - WINDOW + 1, 0)
    hi = tl.minimum((pid_m + 1) * BLOCK_M, L)
    for start_n in range(lo, hi, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < L
        kbase = K + b * skb + h * skh + offs_n[:, None] * skl
        vbase = V + b * svb + h * svh + offs_n[:, None] * svl
        k1 = tl.load(kbase + d1[None, :], mask=mask_n[:, None], other=0.0)
        k2 = tl.load(kbase + d2[None, :], mask=mask_n[:, None], other=0.0)
        v1 = tl.load(vbase + d1[None, :], mask=mask_n[:, None], other=0.0)
        v2 = tl.load(vbase + d2[None, :], mask=mask_n[:, None], other=0.0)
        x = tl.dot(q1, tl.trans(k1)) + tl.dot(q2, tl.trans(k2))
        sig = tl.sigmoid(x)
        # silu'(x) = sig * (1 + x * (1 - sig))
        dsl = sig * (1.0 + x * (1.0 - sig))
        m = (offs_n[None, :] <= offs_m[:, None]) & (offs_m[:, None] - offs_n[None, :] < WINDOW)
        ds = tl.dot(do1, tl.trans(v1)) + tl.dot(do2, tl.trans(v2))
        dx = tl.where(m, ds * dsl / n_t[:, None], 0.0)
        dxb = dx.to(k1.dtype)
        acc1 += tl.dot(dxb, k1)
        acc2 += tl.dot(dxb, k2)
    dqbase = DQ + b * sdbk + h * sdhk + offs_m[:, None] * sdlk
    tl.store(dqbase + d1[None, :], acc1.to(DQ.dtype.element_ty), mask=mask_m[:, None])
    tl.store(dqbase + d2[None, :], acc2.to(DQ.dtype.element_ty), mask=mask_m[:, None])


@triton.jit
def _silu_attn_bwd_dkv(
    Q, K, V, DO, DK, DV,
    L, H,
    sqb, sqh, sql,
    skb, skh, skl,
    svb, svh, svl,
    sdb, sdh, sdl,
    sdbb, sdhb, sdlb,
    WINDOW: tl.constexpr,
    D1: tl.constexpr,
    D2: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < L
    d1 = tl.arange(0, D1)
    d2 = D1 + tl.arange(0, D2)
    kbase = K + b * skb + h * skh + offs_n[:, None] * skl
    vbase = V + b * svb + h * svh + offs_n[:, None] * svl
    k1 = tl.load(kbase + d1[None, :], mask=mask_n[:, None], other=0.0)
    k2 = tl.load(kbase + d2[None, :], mask=mask_n[:, None], other=0.0)
    v1 = tl.load(vbase + d1[None, :], mask=mask_n[:, None], other=0.0)
    v2 = tl.load(vbase + d2[None, :], mask=mask_n[:, None], other=0.0)
    dk1 = tl.zeros((BLOCK_N, D1), dtype=tl.float32)
    dk2 = tl.zeros((BLOCK_N, D2), dtype=tl.float32)
    dv1 = tl.zeros((BLOCK_N, D1), dtype=tl.float32)
    dv2 = tl.zeros((BLOCK_N, D2), dtype=tl.float32)
    # 只有 i in [j_lo, j_hi-1+WINDOW-1] 的 query 对本 key block 有贡献
    m_lo = (pid_n * BLOCK_N) // BLOCK_M * BLOCK_M
    m_hi = tl.minimum(pid_n * BLOCK_N + BLOCK_N + WINDOW - 1, L)
    for start_m in range(m_lo, m_hi, BLOCK_M):
        offs_m = start_m + tl.arange(0, BLOCK_M)
        mask_m = offs_m < L
        qbase = Q + b * sqb + h * sqh + offs_m[:, None] * sql
        dobase = DO + b * sdb + h * sdh + offs_m[:, None] * sdl
        q1 = tl.load(qbase + d1[None, :], mask=mask_m[:, None], other=0.0)
        q2 = tl.load(qbase + d2[None, :], mask=mask_m[:, None], other=0.0)
        do1 = tl.load(dobase + d1[None, :], mask=mask_m[:, None], other=0.0)
        do2 = tl.load(dobase + d2[None, :], mask=mask_m[:, None], other=0.0)
        x = tl.dot(q1, tl.trans(k1)) + tl.dot(q2, tl.trans(k2))
        sig = tl.sigmoid(x)
        dsl = sig * (1.0 + x * (1.0 - sig))
        m = (offs_n[None, :] <= offs_m[:, None]) & (offs_m[:, None] - offs_n[None, :] < WINDOW)
        n_t = tl.minimum(offs_m + 1, WINDOW).to(tl.float32)
        s = tl.where(m, (x * sig) / n_t[:, None], 0.0)
        ds = tl.dot(do1, tl.trans(v1)) + tl.dot(do2, tl.trans(v2))
        dx = tl.where(m, ds * dsl / n_t[:, None], 0.0)
        sb = s.to(do1.dtype)
        dxb = dx.to(do1.dtype)
        dv1 += tl.dot(tl.trans(sb), do1)
        dv2 += tl.dot(tl.trans(sb), do2)
        dk1 += tl.dot(tl.trans(dxb), q1)
        dk2 += tl.dot(tl.trans(dxb), q2)
    dkbase = DK + b * sdbb + h * sdhb + offs_n[:, None] * sdlb
    dvbase = DV + b * sdbb + h * sdhb + offs_n[:, None] * sdlb
    tl.store(dkbase + d1[None, :], dk1.to(DK.dtype.element_ty), mask=mask_n[:, None])
    tl.store(dkbase + d2[None, :], dk2.to(DK.dtype.element_ty), mask=mask_n[:, None])
    tl.store(dvbase + d1[None, :], dv1.to(DV.dtype.element_ty), mask=mask_n[:, None])
    tl.store(dvbase + d2[None, :], dv2.to(DV.dtype.element_ty), mask=mask_n[:, None])


# triton 的 JITFunction 没有启动参数的类型存根，启动处统一走 Any
_FWD = cast(Any, _silu_attn_fwd)
_BWD_DQ = cast(Any, _silu_attn_bwd_dq)
_BWD_DKV = cast(Any, _silu_attn_bwd_dkv)


class _SiluAttn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, window: int):  # pyright: ignore[reportIncompatibleMethodOverride]
        L = q.shape[2]
        out = torch.empty_like(q)
        bm, bn = (16, 32) if q.dtype == torch.float32 else (32, 64)
        _FWD[(triton.cdiv(L, bm), q.shape[0] * q.shape[1])](
            q, k, v, out, L, q.shape[1],
            q.stride(0), q.stride(1), q.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            WINDOW=window, D1=128, D2=32, BLOCK_M=bm, BLOCK_N=bn,
            num_stages=2, num_warps=4,
        )
        ctx.save_for_backward(q, k, v)
        ctx.window = window
        return out

    @staticmethod
    def backward(ctx, do):  # pyright: ignore[reportIncompatibleMethodOverride]
        q, k, v = ctx.saved_tensors
        window = ctx.window
        B, H, L, _D = q.shape
        # autocast 下上游梯度可能被提升成 fp32，kernel 内要求与 k/v 同 dtype
        do = do.to(v.dtype) if do.dtype != v.dtype else do
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        bh = B * H
        bm, bn = (16, 32) if q.dtype == torch.float32 else (32, 64)
        _BWD_DQ[(triton.cdiv(L, bm), bh)](
            q, k, v, do, dq, L, H,
            q.stride(0), q.stride(1), q.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            do.stride(0), do.stride(1), do.stride(2),
            dq.stride(0), dq.stride(1), dq.stride(2),
            WINDOW=window, D1=128, D2=32, BLOCK_M=bm, BLOCK_N=bn,
            num_stages=2, num_warps=4,
        )
        bbm, bbn = (16, 32) if q.dtype == torch.float32 else (32, 32)
        _BWD_DKV[(triton.cdiv(L, bbn), bh)](
            q, k, v, do, dk, dv, L, H,
            q.stride(0), q.stride(1), q.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            do.stride(0), do.stride(1), do.stride(2),
            dk.stride(0), dk.stride(1), dk.stride(2),
            WINDOW=window, D1=128, D2=32, BLOCK_M=bbm, BLOCK_N=bbn,
            num_stages=2, num_warps=8,
        )
        return dq, dk, dv, None


def silu_attn_fused(q, k, v, window: int | None = None):
    """融合前向 + 反向。window=None 表示稠密因果。"""
    return cast(Any, _fused_entry)(q, k, v, window)


@torch._dynamo.disable  # 反向里用 stride()，dynamo 符号形状下会炸；整个入口当 opaque op
def _fused_entry(q, k, v, window: int | None):
    if q.shape[-1] != 160:
        raise ValueError(f"融合 kernel 只支持 head_dim=160，实际 {q.shape[-1]}")
    w = q.shape[2] if window is None else window
    return _SiluAttn.apply(q, k, v, w)
