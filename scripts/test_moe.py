"""验证 MoE 前向/反向：Triton+分组反向 vs 纯 PyTorch 参考实现。"""
from __future__ import annotations

import copy

import torch
import torch.nn.functional as F

from slm.config import SLMConfig
from slm.moe import MoE, sqrtsoftplus


def ref_forward(m: MoE, x: torch.Tensor) -> torch.Tensor:
    """与 MoE.forward 相同的数学，逐 token 展开（自动微分作参考）。"""
    B, L, d = x.shape
    flat = x.reshape(-1, d).float()
    E = m.n_experts
    wg = m.w_gate.view(E, d, m.m_exp)
    wu = m.w_up.view(E, d, m.m_exp)
    wd = m.w_down.view(E, m.m_exp, d)
    scores = sqrtsoftplus(m.gate(flat) + m.e_bias)
    topv, topi = torch.topk(scores, m.topk, dim=-1)
    topv = topv / topv.sum(-1, keepdim=True)
    accs = []
    for i in range(flat.shape[0]):
        acc = torch.zeros(d, device=flat.device)
        for j in range(m.topk):
            e = int(topi[i, j])
            g = flat[i] @ wg[e]
            u = flat[i] @ wu[e]
            h = torch.sigmoid(g) * g * u
            acc = acc + topv[i, j] * (h @ wd[e])
        accs.append(acc)
    out = torch.stack(accs).view(B, L, d)
    sh_out = torch.zeros_like(out)
    for sg, su, sd in zip(m.shared_gates, m.shared_ups, m.shared_downs, strict=True):
        sh_out = sh_out + sd(F.silu(sg(flat)) * su(flat)).view(B, L, d)
    return out + sh_out


def main() -> None:
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")
    cfg = SLMConfig()
    cfg.d_model = 64
    cfg.n_experts = 8
    cfg.m_exp = 64
    cfg.moe_topk = 2
    cfg.n_shared = 2  # 顺带验证多共享专家
    m1 = MoE(cfg).cuda()
    m2 = copy.deepcopy(m1).cuda()
    base = torch.randn(2, 8, cfg.d_model, device="cuda")
    x1 = base.clone().requires_grad_()
    x2 = base.clone().requires_grad_()

    o1 = m1(x1)
    o2 = ref_forward(m2, x2)
    denom = o2.abs().max().item() + 1e-12
    print(f"forward max|diff| = {(o1 - o2).abs().max().item():.3e} (max|ref|={denom:.3e})")

    (o1.float() ** 2).sum().backward()
    (o2.float() ** 2).sum().backward()

    def rel(a, b):
        return ((a - b).abs().max() / (b.abs().max() + 1e-12)).item()

    def abs_err(a, b):
        return (a - b).abs().max().item()

    for name in ("w_gate", "w_up", "w_down"):
        g1, g2 = getattr(m1, name).grad, getattr(m2, name).grad
        print(f"{name}: grad1_none={g1 is None} abs_err={abs_err(g1, g2):.2e} rel_err={rel(g1, g2):.2e}")
    g1, g2 = m1.gate.weight.grad, m2.gate.weight.grad
    print(f"gate.weight: grad1_none={g1 is None} abs_err={abs_err(g1, g2):.2e} rel_err={rel(g1, g2):.2e}")
    for attr in ("shared_gates", "shared_ups", "shared_downs"):
        for i, (mod1, mod2) in enumerate(zip(getattr(m1, attr), getattr(m2, attr), strict=True)):
            g1, g2 = mod1.weight.grad, mod2.weight.grad
            print(f"{attr}[{i}].weight: grad1_none={g1 is None} abs_err={abs_err(g1, g2):.2e} rel_err={rel(g1, g2):.2e}")
    print(f"x.grad: abs_err={abs_err(x1.grad, x2.grad):.2e} rel_err={rel(x1.grad, x2.grad):.2e}")


if __name__ == "__main__":
    main()
