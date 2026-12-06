"""融合 Triton 注意力：数值与梯度（需要 CUDA 且 head_dim=160）。"""

from __future__ import annotations

import pytest
import torch

from slm.attention import causal_mask, silu_attn, silu_attn_window
from slm.attn_dispatch import attn_dense, attn_window, can_fuse
from slm.attn_triton import silu_attn_fused

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA")


def _mk(B, H, L, dt, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(B, H, L, 160, device="cuda", dtype=dt, generator=g)


@pytest.mark.parametrize("dt", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("L", [64, 128, 333])
def test_dense_matches_reference(dt, L):
    q, k, v = _mk(2, 4, L, dt), _mk(2, 4, L, dt, 1), _mk(2, 4, L, dt, 2)
    ref = silu_attn(q, k, v, causal_mask(L, L, device="cuda"))
    got = silu_attn_fused(q, k, v, None)
    rel = (got.float() - ref.float()).abs().max().item() / ref.float().abs().max().item()
    assert rel < (2e-2 if dt == torch.bfloat16 else 5e-3), rel


@pytest.mark.parametrize("window", [1, 8, 17])
def test_window_matches_reference(window):
    L = 256
    dt = torch.bfloat16
    q, k, v = _mk(1, 4, L, dt), _mk(1, 4, L, dt, 1), _mk(1, 4, L, dt, 2)
    ref = silu_attn_window(q, k, v, window)
    got = silu_attn_fused(q, k, v, window)
    rel = (got.float() - ref.float()).abs().max().item() / ref.float().abs().max().item()
    assert rel < 2e-2, rel


@pytest.mark.parametrize("window", [None, 8])
def test_gradients_match(window):
    L = 128
    dt = torch.bfloat16
    q0, k0, v0 = _mk(1, 4, L, dt), _mk(1, 4, L, dt, 1), _mk(1, 4, L, dt, 2)
    do = _mk(1, 4, L, dt, 3)
    m = causal_mask(L, L, device="cuda")

    q1, k1, v1 = q0.clone().requires_grad_(), k0.clone().requires_grad_(), v0.clone().requires_grad_()
    ref = silu_attn(q1, k1, v1, m) if window is None else silu_attn_window(q1, k1, v1, window)
    (ref.float() * do.float()).sum().backward()

    q2, k2, v2 = q0.clone().requires_grad_(), k0.clone().requires_grad_(), v0.clone().requires_grad_()
    got = silu_attn_fused(q2, k2, v2, window)
    (got.float() * do.float()).sum().backward()

    for name, a, b in (("dq", q1.grad, q2.grad), ("dk", k1.grad, k2.grad), ("dv", v1.grad, v2.grad)):
        assert a is not None and b is not None
        scale = a.float().abs().max().clamp(min=1e-9).item()
        rel = (a.float() - b.float()).abs().max().item() / scale
        assert rel < 3e-2, f"{name} rel {rel}"


def test_dispatch_falls_back_on_other_head_dim():
    q = torch.randn(1, 4, 32, 16, device="cuda", dtype=torch.bfloat16)
    assert not can_fuse(q)
    k, v = torch.randn_like(q), torch.randn_like(q)
    ref = silu_attn(q, k, v, causal_mask(32, 32, device="cuda"))
    got = attn_dense(q, k, v)
    assert torch.allclose(got, ref, atol=1e-3)


def test_dispatch_uses_fusion_for_160():
    q = torch.randn(1, 4, 64, 160, device="cuda", dtype=torch.bfloat16)
    assert can_fuse(q)
    k, v = torch.randn_like(q), torch.randn_like(q)
    ref = silu_attn_window(q, k, v, 8)
    got = attn_window(q, k, v, 8)
    rel = (got.float() - ref.float()).abs().max().item() / ref.float().abs().max().item()
    assert rel < 2e-2, rel
