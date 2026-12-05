"""MoE：128 专家 + 1 共享专家，sqrtsoftplus 门控 + DeepSeek 偏置负载均衡（无 aux loss）。"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def sqrtsoftplus(x: torch.Tensor) -> torch.Tensor:
    """√(log(1+eˣ))，抄 DSV4。"""
    return torch.sqrt(F.softplus(x))


class MoE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg.d_model
        self.n_experts = cfg.n_experts
        self.m_exp = cfg.m_exp
        self.topk = cfg.moe_topk
        self.gate = nn.Linear(d, cfg.n_experts, bias=False)
        # 负载均衡 bias（auxiliary-loss-free，训练时按负载动态调，不进梯度）
        self.register_buffer("e_bias", torch.zeros(cfg.n_experts))
        # 专家：SwiGLU（gate/up/down 三矩阵）
        self.w_gate = nn.Parameter(torch.empty(cfg.n_experts, d, self.m_exp))
        self.w_up = nn.Parameter(torch.empty(cfg.n_experts, d, self.m_exp))
        self.w_down = nn.Parameter(torch.empty(cfg.n_experts, self.m_exp, d))
        # 共享专家（始终激活，输出直接累加）
        self.shared_gate = nn.Linear(d, self.m_exp, bias=False)
        self.shared_up = nn.Linear(d, self.m_exp, bias=False)
        self.shared_down = nn.Linear(self.m_exp, d, bias=False)
        self._init()

    def _init(self):
        std = 0.02
        nn.init.normal_(self.w_gate, std=std)
        nn.init.normal_(self.w_up, std=std)
        nn.init.normal_(self.w_down, std=std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, d = x.shape
        N = B * L
        flat = x.view(N, d)
        scores = sqrtsoftplus(self.gate(flat) + self.e_bias)  # (N, E)
        topk_scores, topk_idx = torch.topk(scores, self.topk, dim=-1)  # (N, K)
        topk_scores = topk_scores / topk_scores.sum(-1, keepdim=True)

        out = torch.zeros_like(flat)
        for k in range(self.topk):
            eid = topk_idx[:, k]  # (N,)
            wg = self.w_gate[eid]  # (N, d, m_exp)
            wu = self.w_up[eid]
            wd = self.w_down[eid]
            x1 = torch.bmm(flat.unsqueeze(1), wg).squeeze(1)  # (N, m_exp)
            x2 = torch.bmm(flat.unsqueeze(1), wu).squeeze(1)
            h = F.silu(x1) * x2
            o = torch.bmm(h.unsqueeze(1), wd).squeeze(1)  # (N, d)
            out = out + o * topk_scores[:, k].unsqueeze(-1)

        sh = F.silu(self.shared_gate(flat)) * self.shared_up(flat)
        out = out + self.shared_down(sh)
        return out.view(B, L, d)

    def update_bias(self, expert_counts: torch.Tensor, lr: float = 1e-3) -> None:
        """偏置负载均衡：训练时按每专家 token 数调 e_bias（超载减、欠载加）。"""
        avg = expert_counts.float().mean()
        adjust = (expert_counts.float() - avg) / (avg + 1e-8)
        self.e_bias.data -= lr * adjust
