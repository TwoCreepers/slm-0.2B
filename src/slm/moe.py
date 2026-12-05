"""MoE：128 专家 + 1 共享专家，sqrtsoftplus 门控 + DeepSeek 偏置负载均衡（无 aux loss）。

专家权重用 ParameterList（每专家独立 2D，便于 Muon）；前向分组实现（index_add 累加）。
负载均衡：forward 在 grad enabled 时累加 _acc_counts（每专家 token 数），训练循环 step 后调 update_bias。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def sqrtsoftplus(x: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(F.softplus(x))


class MoE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg.d_model
        self.n_experts = cfg.n_experts
        self.m_exp = cfg.m_exp
        self.topk = cfg.moe_topk
        self.gate = nn.Linear(d, cfg.n_experts, bias=False)
        self.register_buffer("e_bias", torch.zeros(cfg.n_experts))
        self.w_gate = nn.ParameterList([nn.Parameter(torch.empty(d, self.m_exp)) for _ in range(cfg.n_experts)])
        self.w_up = nn.ParameterList([nn.Parameter(torch.empty(d, self.m_exp)) for _ in range(cfg.n_experts)])
        self.w_down = nn.ParameterList([nn.Parameter(torch.empty(self.m_exp, d)) for _ in range(cfg.n_experts)])
        self.shared_gate = nn.Linear(d, self.m_exp, bias=False)
        self.shared_up = nn.Linear(d, self.m_exp, bias=False)
        self.shared_down = nn.Linear(self.m_exp, d, bias=False)
        self._acc_counts = None
        self._init()

    def _init(self):
        std = 0.02
        for lst in (self.w_gate, self.w_up, self.w_down):
            for p in lst:
                nn.init.normal_(p, std=std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, d = x.shape
        N = B * L
        flat = x.view(N, d)
        scores = sqrtsoftplus(self.gate(flat) + self.e_bias)
        topk_scores, topk_idx = torch.topk(scores, self.topk, dim=-1)
        topk_scores = topk_scores / topk_scores.sum(-1, keepdim=True)

        exp_ids = topk_idx.reshape(-1)
        tok_ids = torch.arange(N, device=x.device).repeat_interleave(self.topk)
        w = topk_scores.reshape(-1)

        out = torch.zeros_like(flat)
        for e in exp_ids.unique().tolist():
            sel = exp_ids == e
            sel_tok = tok_ids[sel]
            sel_w = w[sel]
            xe = flat[sel_tok]
            h = F.silu(xe @ self.w_gate[e]) * (xe @ self.w_up[e])
            o = h @ self.w_down[e]
            out.index_add_(0, sel_tok, o * sel_w.unsqueeze(-1))

        sh = F.silu(self.shared_gate(flat)) * self.shared_up(flat)
        out = out + self.shared_down(sh)

        if torch.is_grad_enabled():
            counts = torch.bincount(exp_ids, minlength=self.n_experts)
            if self._acc_counts is None:
                self._acc_counts = counts.detach().clone()
            else:
                self._acc_counts = self._acc_counts + counts.detach()

        return out.view(B, L, d)

    def update_bias(self, expert_counts: torch.Tensor, lr: float = 1e-3) -> None:
        avg = expert_counts.float().mean()
        adjust = (expert_counts.float() - avg) / (avg + 1e-8)
        self.e_bias.data -= lr * adjust
