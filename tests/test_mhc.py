"""mHC：双随机投影、n 流汇聚，以及「各流必须真的分化」这条非退化性回归。"""

from __future__ import annotations

import torch

from slm.mhc import MHC, doubly_stochastic
from slm.model import SLM


def test_doubly_stochastic_is_approximately_normalized() -> None:
    """Sinkhorn 固定只跑 5 次，是「近似」双随机投影：随机矩阵上残差约 1e-3。"""
    weight = doubly_stochastic(torch.randn(3, 4, 4))
    assert torch.allclose(weight.sum(-1), torch.ones(3, 4), atol=5e-3)
    assert torch.allclose(weight.sum(-2), torch.ones(3, 4), atol=5e-3)
    assert bool((weight > 0).all())


def test_init_res_is_near_identity(make_cfg) -> None:
    mhc = MHC(make_cfg(mhc_n=2), n_groups=2)
    assert torch.allclose(doubly_stochastic(mhc.res_raw[0]), torch.eye(2), atol=0.05)


def test_post_init_breaks_flow_symmetry(make_cfg) -> None:
    """各流的 H_post 初值必须不同，这是 mHC 不退化的前提（见 mhc.py 注释）。"""
    mhc = MHC(make_cfg(mhc_n=2), n_groups=4)
    assert not torch.allclose(mhc.post[:, 0], mhc.post[:, 1])
    assert torch.allclose(mhc.post.sum(-1), torch.ones(4), atol=1e-6)


def test_pre_mix_matches_manual_convex_combination(make_cfg) -> None:
    mhc = MHC(make_cfg(mhc_n=2), n_groups=2)
    x = torch.randn(1, 5, 2, 8)
    weight = torch.softmax(mhc.pre_raw[0], dim=-1)
    want = x[:, :, 0] * weight[0] + x[:, :, 1] * weight[1]
    assert torch.allclose(mhc.pre_mix(x, 0), want)


def test_flows_diverge_after_a_few_steps(make_cfg, device) -> None:
    """曾经的 bug：初始完全对称 -> 各流永远相同 -> mHC 只是普通残差（42k 步实测差值为 0）。"""
    cfg = make_cfg(max_loop=4, attn_loop_group_boundaries=(2, 4), mhc_loop_group_boundaries=(2, 4))
    model = SLM(cfg).to(device).eval()
    tokens = torch.randint(1, 256, (1, 64), device=device)
    with torch.no_grad():
        flows = model.encode(tokens)
        assert torch.equal(flows[:, :, 0], flows[:, :, 1]), "encode 之后各流初始应相同"
        out = model.loop(flows, steps=4)
        diff = (out[:, :, 0] - out[:, :, 1]).abs().max().item()
        mixed = model.loop.mhc.pre_mix(out, 0)
        plain = out.mean(dim=2)
        assert diff > 0, "4 步之后各流仍完全相同：mHC 退化成普通残差"
        # pre_raw 初值全 0 -> softmax 均匀，所以此刻 H_pre 恰好等于算术平均；
        # 只有训练后 softmax 权重非均匀，两者的差别才显现。
        assert torch.allclose(mixed, plain)
        model.loop.mhc.pre_raw.add_(torch.randn_like(model.loop.mhc.pre_raw))
        assert not torch.allclose(model.loop.mhc.pre_mix(out, 0), plain)

def test_flow_diff_diagnostic(make_cfg, device) -> None:
    """flow_diff 只在 track_flow_diff=True 时计算，用于监控 mHC 是否塌回对称。"""
    cfg = make_cfg(max_loop=2, attn_loop_group_boundaries=(1, 2), mhc_loop_group_boundaries=(1, 2))
    model = SLM(cfg).to(device).eval()
    tokens = torch.randint(1, 256, (1, 32), device=device)
    assert model.loop.flow_diff is None
    with torch.no_grad():
        model(tokens, loop_steps=2)
    assert model.loop.flow_diff is None, "默认不该有额外开销"
    model.loop.track_flow_diff = True
    with torch.no_grad():
        model(tokens, loop_steps=2)
    assert model.loop.flow_diff is not None
    assert model.loop.flow_diff > 0, "各流已分化，差异应大于 0"
