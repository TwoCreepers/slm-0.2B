"""MoE：128 专家 + 1 共享专家，sqrtsoftplus 门控 + DeepSeek 偏置负载均衡（无 aux loss）。

专家权重 3D 连续存储（triton 直接传指针）；前向用 triton fused kernel（分组 gate/up/down）。
内部全 fp32（精度），输出回原 dtype；负载均衡 forward 累加 _acc_counts。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .moe_triton import moe_fused


def sqrtsoftplus(x: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(F.softplus(x))


class MoE(nn.Module):
    e_bias: torch.Tensor
    _acc_counts: torch.Tensor | None
    _token_mask: torch.Tensor | None

    def __init__(self, cfg):
        super().__init__()
        d = cfg.d_model
        self.n_experts = cfg.n_experts
        self.m_exp = cfg.m_exp
        self.topk = cfg.moe_topk
        self.gate = nn.Linear(d, cfg.n_experts, bias=False)
        self.register_buffer("e_bias", torch.zeros(cfg.n_experts))
        # 2D 连续存储（Muon 支持 2D leaf；forward 里 view 成 3D 给 triton）
        self.w_gate = nn.Parameter(torch.empty(cfg.n_experts * d, self.m_exp))
        self.w_up = nn.Parameter(torch.empty(cfg.n_experts * d, self.m_exp))
        self.w_down = nn.Parameter(torch.empty(cfg.n_experts * self.m_exp, d))
        self.shared_gate = nn.Linear(d, self.m_exp, bias=False)
        self.shared_up = nn.Linear(d, self.m_exp, bias=False)
        self.shared_down = nn.Linear(self.m_exp, d, bias=False)
        self._acc_counts = None
        self._token_mask = None  # (B, L) patch 级有效 mask；PAD 不计入负载统计
        self._init()

    def _init(self):
        std = 0.02
        nn.init.normal_(self.w_gate, std=std)
        nn.init.normal_(self.w_up, std=std)
        nn.init.normal_(self.w_down, std=std)

    @torch.compiler.disable
    def forward(self, x: torch.Tensor) -> torch.Tensor:  # pyright: ignore[reportIncompatibleMethodOverride]
        B, L, d = x.shape
        N = B * L
        flat = x.view(N, d).float()  # 内部 fp32
        scores = sqrtsoftplus(self.gate(flat) + self.e_bias)
        topk_scores, topk_idx = torch.topk(scores, self.topk, dim=-1)
        topk_scores = topk_scores / topk_scores.sum(-1, keepdim=True)

        exp_ids = topk_idx.reshape(-1)
        tok_ids = torch.arange(N, device=x.device).repeat_interleave(self.topk)
        w = topk_scores.reshape(-1)
        sorted_exp, order = exp_ids.sort()
        sorted_tok = tok_ids[order]
        sorted_w = w[order]
        counts = torch.bincount(exp_ids, minlength=self.n_experts)
        offsets = torch.cat([torch.zeros(1, device=x.device, dtype=torch.long), counts.cumsum(0)])

        out = torch.zeros(N, d, device=x.device, dtype=torch.float32)
        E = self.n_experts
        moe_fused(
            flat,
            self.w_gate.view(E, d, self.m_exp),
            self.w_up.view(E, d, self.m_exp),
            self.w_down.view(E, self.m_exp, d),
            out,
            offsets,
            sorted_tok,
            sorted_w,
            d,
            self.m_exp,
        )

        sh = F.silu(self.shared_gate(flat)) * self.shared_up(flat)
        out = out + self.shared_down(sh)

        if torch.is_grad_enabled():
            if self._token_mask is None:
                stat_counts = counts
            else:
                valid = self._token_mask.reshape(-1).bool()
                stat_counts = torch.bincount(exp_ids.reshape(N, self.topk)[valid].reshape(-1), minlength=self.n_experts)
            if self._acc_counts is None:
                self._acc_counts = stat_counts.detach().clone()
            else:
                self._acc_counts = self._acc_counts + stat_counts.detach()

        return out.view(B, L, d).to(x.dtype)

    def update_bias(self, expert_counts: torch.Tensor, lr: float = 1e-3) -> None:
        avg = expert_counts.float().mean()
        adjust = (expert_counts.float() - avg) / (avg + 1e-8)
        self.e_bias.data -= lr * adjust
