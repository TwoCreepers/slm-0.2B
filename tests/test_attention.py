"""分块滑窗注意力必须与稠密因果滑窗数值等价（前向 + 反向）。"""

from __future__ import annotations

import pytest
import torch

from slm.attention import causal_mask, silu_attn, silu_attn_window

# (B, H, L, D, window)：含不到一个 chunk、跨 chunk 边界、超长三种情况
SHAPES = [
    (2, 4, 1000, 16, 8),
    (2, 3, 64, 8, 8),
    (1, 4, 3000, 16, 8),
    (1, 2, 129, 4, 4),
]


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("chunk", [256, 1024])
def test_chunked_window_matches_dense(shape: tuple[int, int, int, int, int], chunk: int) -> None:
    B, H, L, D, window = shape
    q, k, v = (torch.randn(B, H, L, D) for _ in range(3))
    a = torch.randn(H)
    ref = silu_attn(q, k, v, a, causal_mask(L, L, window))
    got = silu_attn_window(q, k, v, a, window, chunk=chunk)
    assert torch.allclose(ref, got, atol=1e-5)


def test_chunked_window_backward_matches_dense() -> None:
    L, H, D, window = 512, 4, 16, 8
    q, k, v = (torch.randn(1, H, L, D) for _ in range(3))
    a = torch.randn(H)
    ref_inputs = [t.detach().clone().requires_grad_() for t in (q, k, v)] + [a.detach().clone().requires_grad_()]
    got_inputs = [t.detach().clone().requires_grad_() for t in (q, k, v)] + [a.detach().clone().requires_grad_()]
    ref_q, ref_k, ref_v, ref_a = ref_inputs
    got_q, got_k, got_v, got_a = got_inputs
    silu_attn(ref_q, ref_k, ref_v, ref_a, causal_mask(L, L, window)).sum().backward()
    silu_attn_window(got_q, got_k, got_v, got_a, window).sum().backward()
    for name, ref_t, got_t in zip(("q", "k", "v", "a"), ref_inputs, got_inputs, strict=True):
        assert ref_t.grad is not None, name
        assert got_t.grad is not None, name
        assert torch.allclose(ref_t.grad, got_t.grad, atol=1e-5), name


def test_group_masks_are_dual() -> None:
    """下采样每行 f 个 key，上采样每行恰 1 个 key——方向搞反就是当初 loss 卡在 ln(259) 的 bug。"""
    from slm.attention import group_mask, group_mask_expand

    groups, factor = 16, 4
    up = group_mask_expand(groups * factor, groups, factor)
    down = group_mask(groups, groups * factor, factor)
    assert torch.equal(up.sum(-1), torch.ones(groups * factor))
    assert torch.equal(down.sum(-1), torch.full((groups,), float(factor)))
    for i in range(0, groups * factor, factor):
        for j in range(1, factor):
            assert torch.equal(up[i], up[i + j])
