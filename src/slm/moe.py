"""MoE：128 专家 + 1 共享专家，sqrtsoftplus 门控 + DeepSeek 偏置负载均衡（无 aux loss）。

专家权重用 ParameterList（每专家独立 2D，便于 Muon）；前向 sort-based 分组：
topk 后按专家 sort 一次，连续 segment 切片做 matmul（避免重复 boolean indexing）。
负载均衡：forward 在 grad enabled 时累加 _acc_counts，训练循环 step 后调 update_bias。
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

    @torch.compiler.disable
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, d = x.shape
        N = B * L
        flat = x.view(N, d)
        scores = sqrtsoftplus(self.gate(flat) + self.e_bias)
        topk_scores, topk_idx = torch.topk(scores, self.topk, dim=-1)
        topk_scores = topk_scores / topk_scores.sum(-1, keepdim=True)

        exp_ids = topk_idx.reshape(-1)  # (N*K,)
        tok_ids = torch.arange(N, device=x.device).repeat_interleave(self.topk)
        w = topk_scores.reshape(-1)

        # sort by expert（一次），连续 segment
        sorted_exp, order = exp_ids.sort()
        sorted_tok = tok_ids[order]
        sorted_w = w[order]
        counts = torch.bincount(exp_ids, minlength=self.n_experts)
        offsets = torch.cat([torch.zeros(1, device=x.device, dtype=torch.long), counts.cumsum(0)]).cpu().tolist()

        out = torch.zeros_like(flat)
        for e in range(self.n_experts):
            s, t = offsets[e], offsets[e + 1]
            if t <= s:
                continue
            seg_tok = sorted_tok[s:t]
            seg_w = sorted_w[s:t]
            xe = flat[seg_tok]  # (n_e, d)
            h = F.silu(xe @ self.w_gate[e]) * (xe @ self.w_up[e])  # (n_e, m_exp)
            o = h @ self.w_down[e]  # (n_e, d)
            out.index_add_(0, seg_tok, o * seg_w.unsqueeze(-1))

        sh = F.silu(self.shared_gate(flat)) * self.shared_up(flat)
        out = out + self.shared_down(sh)

        if torch.is_grad_enabled():
            c = torch.bincount(exp_ids, minlength=self.n_experts)
            if self._acc_counts is None:
                self._acc_counts = c.detach().clone()
            else:
                self._acc_counts = self._acc_counts + c.detach()

        return out.view(B, L, d)

    def update_bias(self, expert_counts: torch.Tensor, lr: float = 1e-3) -> None:
        avg = expert_counts.float().mean()
        adjust = (expert_counts.float() - avg) / (avg + 1e-8)
        self.e_bias.data -= lr * adjust
