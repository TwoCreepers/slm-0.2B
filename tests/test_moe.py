"""MoE：分组 bmm 前向/反向 vs 纯 PyTorch 参考实现（含多共享专家、bf16 与负载统计）。"""

from __future__ import annotations

import copy
from collections.abc import Callable

import torch
import torch.nn.functional as F

from slm.config import SLMConfig
from slm.moe import MoE, sqrtsoftplus


def _ref_forward(module: MoE, x: torch.Tensor) -> torch.Tensor:
    """与 MoE.forward 相同的数学，逐 token 展开，交给 autograd 当参考。"""
    B, L, d = x.shape
    flat = x.reshape(-1, d).float()
    E, m = module.n_experts, module.m_exp
    w_gate = module.w_gate.view(E, d, m)
    w_up = module.w_up.view(E, d, m)
    w_down = module.w_down.view(E, m, d)
    scores = sqrtsoftplus(module.gate(flat) + module.e_bias)
    topk_scores, topk_idx = torch.topk(scores, module.topk, dim=-1)
    topk_scores = topk_scores / topk_scores.sum(-1, keepdim=True)
    acc = torch.zeros(flat.shape[0], d, device=flat.device)
    for i in range(flat.shape[0]):
        for j in range(module.topk):
            e = int(topk_idx[i, j])
            g = flat[i] @ w_gate[e]
            u = flat[i] @ w_up[e]
            h = torch.sigmoid(g) * g * u  # silu(g) * u
            acc[i] = acc[i] + topk_scores[i, j] * (h @ w_down[e])
    for gate, up, down in zip(module.shared_gates, module.shared_ups, module.shared_downs, strict=True):
        acc = acc + down(F.silu(gate(flat)) * up(flat))
    return acc.view(B, L, d)


def _make_pair(make_cfg: Callable[..., SLMConfig], device: str) -> tuple[MoE, MoE, torch.Tensor]:
    cfg = make_cfg(n_shared=2)
    fused = MoE(cfg).to(device)
    ref = copy.deepcopy(fused)
    base = torch.randn(2, 8, cfg.d_model, device=device)
    return fused, ref, base


def test_forward_matches_reference(make_cfg, device) -> None:
    fused, ref, base = _make_pair(make_cfg, device)
    got = fused(base.clone().requires_grad_())
    want = _ref_forward(ref, base.clone().requires_grad_())
    scale = want.abs().max().item() + 1e-12
    assert (got - want).abs().max().item() < 1e-4 * scale


def test_bf16_matches_fp32_reference(make_cfg, device) -> None:
    """autocast 下专家 matmul 走 bf16；相对 fp32 参考只允许 bf16 量级误差。"""
    fused, ref, base = _make_pair(make_cfg, device)
    got = fused(base.to(torch.bfloat16).requires_grad_()).float()
    want = _ref_forward(ref, base.clone().requires_grad_())
    scale = want.abs().max().item() + 1e-12
    assert (got - want).abs().max().item() < 3e-2 * scale


def test_backward_matches_reference(make_cfg, device) -> None:
    fused, ref, base = _make_pair(make_cfg, device)
    x1 = base.clone().requires_grad_()
    x2 = base.clone().requires_grad_()
    (fused(x1).float() ** 2).sum().backward()
    (_ref_forward(ref, x2).float() ** 2).sum().backward()

    pairs: list[tuple[str, torch.Tensor | None, torch.Tensor | None]] = [
        (name, getattr(fused, name).grad, getattr(ref, name).grad) for name in ("w_gate", "w_up", "w_down")
    ]
    pairs.append(("gate", fused.gate.weight.grad, ref.gate.weight.grad))
    for attr in ("shared_gates", "shared_ups", "shared_downs"):
        for i, (mod1, mod2) in enumerate(zip(getattr(fused, attr), getattr(ref, attr), strict=True)):
            pairs.append((f"{attr}[{i}]", mod1.weight.grad, mod2.weight.grad))
    pairs.append(("x", x1.grad, x2.grad))

    for name, got, want in pairs:
        assert got is not None, f"{name} 没有梯度"
        assert want is not None, f"{name} 参考实现没有梯度"
        assert torch.allclose(got, want, rtol=1e-2, atol=1e-4), f"{name} 梯度不一致"


def test_every_shared_expert_gets_gradient(make_cfg, device) -> None:
    cfg = make_cfg(n_shared=3)
    module = MoE(cfg).to(device)
    module(torch.randn(2, 8, cfg.d_model, device=device)).sum().backward()
    for attr in ("shared_gates", "shared_ups", "shared_downs"):
        mods = list(getattr(module, attr))
        assert len(mods) == 3
        for i, mod in enumerate(mods):
            assert mod.weight.grad is not None, f"{attr}[{i}] 没有梯度"


def test_pad_tokens_excluded_from_load_stats(make_cfg, device) -> None:
    """PAD token 不该进专家负载统计，否则 bias 平衡会被 padding 带偏。"""
    cfg = make_cfg()
    module = MoE(cfg).to(device)
    x = torch.randn(2, 8, cfg.d_model, device=device)
    mask = torch.zeros(2, 8, device=device)
    mask[:, :4] = 1.0  # 只有一半是有效 token
    module._token_mask = mask
    module(x)
    assert module._acc_counts is not None
    assert int(module._acc_counts.sum()) == 2 * 4 * cfg.moe_topk


def test_update_bias_penalizes_hot_experts(make_cfg) -> None:
    module = MoE(make_cfg())
    counts = torch.zeros(module.n_experts)
    counts[0] = 100.0
    module.update_bias(counts)
    assert module.e_bias[0] < 0 < module.e_bias[1]


def test_end_to_end_gradients(make_cfg, device) -> None:
    """整模型一步前反向：专家/门控/共享专家都该拿到梯度。"""
    from slm.model import SLM

    cfg = make_cfg()
    model = SLM(cfg).to(device)
    tokens = torch.randint(1, 256, (1, cfg.max_len), device=device)
    model(tokens, loop_steps=2).float().mean().backward()
    moe = model.loop.moe
    for name in ("w_gate", "w_up", "w_down"):
        grad = getattr(moe, name).grad
        assert grad is not None and grad.norm() > 0, name
    assert moe.gate.weight.grad is not None
    assert moe.shared_gates[0].weight.grad is not None
