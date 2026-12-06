"""MoE：128 专家（topk 路由）+ n_shared 个共享专家，sqrtsoftplus 门控 + DeepSeek 偏置负载均衡（无 aux loss）。

专家计算用「按专家分组 + padding 成 (E, max_n, ·) 一次 bmm」，计算 dtype 跟随 autocast（bf16 训练），
路由分数保持 fp32、输出累加保持 fp32。三组专家权重由 LoopBlock 每轮循环 cast 一次（expanded_weights），
避免 16 步各存一份 bf16 副本（188.7M 参数 ×2B ×16 ≈ 6GB）。
实测（4050 6GB, N=2048 token）：老的 Triton fused 前向 74.4ms，分组 bmm fp32 43ms、bf16 31ms。
"""

from __future__ import annotations

from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F


def sqrtsoftplus(x: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(F.softplus(x))


def _group_index(expert_sorted: torch.Tensor, offsets: torch.Tensor, max_n: int) -> torch.Tensor:
    """k 个 (token, expert) 对 -> padding 后 (E*max_n) 的槽位下标（专家内连续排列）。

    slot = row + expert*max_n - offsets[expert]；expert 已按升序排好，
    所以 offsets[expert] 一次 gather 即可，省掉两次 repeat_interleave + arange(E)。
    """
    rows = torch.arange(expert_sorted.numel(), device=expert_sorted.device)
    return rows + expert_sorted * max_n - offsets[expert_sorted]


def moe_experts(
    flat: torch.Tensor,
    weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    offsets: torch.Tensor,
    sorted_tok: torch.Tensor,
    sorted_w: torch.Tensor,
    max_n: int,
    expert_sorted: torch.Tensor,
) -> torch.Tensor:
    """分组 bmm：把每个专家的 token 塞进 padding 槽位，一次算完全部专家。

    weights 是已经 view 成 (E,d,m)/(E,m,d) 且 cast 到计算 dtype 的三组权重。
    """
    w_gate, w_up, w_down = weights
    E, d, m = w_gate.shape
    N = flat.shape[0]
    idx = _group_index(expert_sorted, offsets, max_n)
    X = torch.zeros(E * max_n, d, device=flat.device, dtype=flat.dtype)
    X.index_copy_(0, idx, flat[sorted_tok])
    X = X.view(E, max_n, d)
    h = F.silu(torch.bmm(X, w_gate)) * torch.bmm(X, w_up)  # (E, max_n, m)
    o = torch.bmm(h, w_down).reshape(-1, d)[idx]  # (k, d)
    # topk 个专家输出相加放 fp32，别用 bf16 舍入
    out = torch.zeros(N, d, device=flat.device, dtype=torch.float32)
    out.index_add_(0, sorted_tok, o.float() * sorted_w.unsqueeze(-1).float())
    return out


class MoE(nn.Module):
    e_bias: torch.Tensor
    _acc_counts: torch.Tensor | None
    _token_mask: torch.Tensor | None

    def __init__(self, cfg):
        super().__init__()
        d = cfg.d_model
        self.d_model = d
        self.n_experts = cfg.n_experts
        self.m_exp = cfg.m_exp
        self.topk = cfg.moe_topk
        self.gate = nn.Linear(d, cfg.n_experts, bias=False)
        self.register_buffer("e_bias", torch.zeros(cfg.n_experts))
        # 2D 连续存储（Muon 支持 2D leaf；forward 里 view 成 3D 给 bmm）
        self.w_gate = nn.Parameter(torch.empty(cfg.n_experts * d, self.m_exp))
        self.w_up = nn.Parameter(torch.empty(cfg.n_experts * d, self.m_exp))
        self.w_down = nn.Parameter(torch.empty(cfg.n_experts * self.m_exp, d))
        # 共享专家：n_shared 个，每个 token 都过全部共享专家（无门控），输出累加。
        if cfg.n_shared < 1:
            raise ValueError(f"n_shared 必须 >= 1，实际 {cfg.n_shared}")
        self.n_shared = cfg.n_shared
        self.shared_gates = nn.ModuleList([nn.Linear(d, self.m_exp, bias=False) for _ in range(self.n_shared)])
        self.shared_ups = nn.ModuleList([nn.Linear(d, self.m_exp, bias=False) for _ in range(self.n_shared)])
        self.shared_downs = nn.ModuleList([nn.Linear(self.m_exp, d, bias=False) for _ in range(self.n_shared)])
        self._acc_counts = None
        self._token_mask = None  # (B, L) patch 级有效 mask；PAD 不计入负载统计
        self._prepared: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self._prepared_shared: tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], ...] | None = None
        self._init()

    def _init(self):
        std = 0.02
        nn.init.normal_(self.w_gate, std=std)
        nn.init.normal_(self.w_up, std=std)
        nn.init.normal_(self.w_down, std=std)

    def expanded_weights(self, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """三组专家权重 view + cast 到计算 dtype。每轮循环只调一次：调用方负责缓存。"""
        E, d, m = self.n_experts, self.d_model, self.m_exp
        return (
            self.w_gate.view(E, d, m).to(dtype),
            self.w_up.view(E, d, m).to(dtype),
            self.w_down.view(E, m, d).to(dtype),
        )

    def set_prepared_weights(self, weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None) -> None:
        """缓存 cast 好的专家权重（LoopBlock 每轮设置一次，结束清空）。

        共享专家也跟着 cast：它们原先在 fp32 的 SIMT 上算，走 bf16 能用 tensor core。
        """
        self._prepared = weights
        if weights is None:
            self._prepared_shared = None
        else:
            dt = weights[0].dtype
            self._prepared_shared = tuple(
                (
                    cast(torch.Tensor, sg.weight).to(dt),
                    cast(torch.Tensor, su.weight).to(dt),
                    cast(torch.Tensor, sd.weight).to(dt),
                )
                for sg, su, sd in zip(self.shared_gates, self.shared_ups, self.shared_downs, strict=True)
            )

    def _route(
        self, flat: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """路由：返回 (offsets, sorted_tok, sorted_w, expert_sorted, counts, exp_ids)。

        分数用 fp32 算，所有下标都在 GPU 上生成，不回 CPU（max_n 由需要 padding 的 bmm 路径自己算）。
        """
        scores = sqrtsoftplus(self.gate(flat.float()) + self.e_bias)
        topk_scores, topk_idx = torch.topk(scores, self.topk, dim=-1)
        topk_scores = topk_scores / topk_scores.sum(-1, keepdim=True)
        K = self.topk
        exp_ids = topk_idx.reshape(-1)
        w = topk_scores.reshape(-1)
        _, order = exp_ids.sort()
        sorted_tok = order // K  # 位置 p 对应 token p//K，省一次 arange+repeat_interleave
        sorted_w = w[order]
        expert_sorted = exp_ids[order]
        # 不用 torch.bincount：它内部会做 CPU<->CUDA 拷贝（CUDA graph 捕获会直接失败，
        # 平时也等于每步偷偷同步一次）。scatter_add_ 是纯 GPU 的，整数计数与顺序无关。
        counts = torch.zeros(self.n_experts, device=exp_ids.device, dtype=torch.int64)
        counts.scatter_add_(0, exp_ids, torch.ones_like(exp_ids))
        offsets = counts.cumsum(0) - counts  # 前缀和起点，省掉 cat+zeros
        return offsets, sorted_tok, sorted_w, expert_sorted, counts, exp_ids

    @torch.compiler.disable  # _route 里有 int(counts.max()) 同步，编不过；实测放开也只省 3ms
    def forward(self, x: torch.Tensor) -> torch.Tensor:  # pyright: ignore[reportIncompatibleMethodOverride]
        B, L, d = x.shape
        flat = x.reshape(B * L, d)  # 计算 dtype 跟 autocast 走：bf16 训练走 tensor core
        offsets, sorted_tok, sorted_w, expert_sorted, counts, exp_ids = self._route(flat)
        weights = self._prepared if self._prepared is not None else self.expanded_weights(flat.dtype)
        max_n = int(counts.max()) if counts.numel() else 0
        if max_n == 0:
            out = torch.zeros(flat.shape[0], d, device=flat.device, dtype=torch.float32)
        else:
            out = moe_experts(flat, weights, offsets, sorted_tok, sorted_w, max_n, expert_sorted)

        # 共享专家只有 1~4 组：有 cast 好的权重就走 bf16 tensor core，累加仍在 fp32
        sh_out = torch.zeros_like(out)
        if self._prepared_shared is not None:
            for wg, wu, wd in self._prepared_shared:
                sh_out = sh_out + F.linear(F.silu(F.linear(flat, wg)) * F.linear(flat, wu), wd).float()
        else:
            sh_in = flat.float()
            for sg, su, sd in zip(self.shared_gates, self.shared_ups, self.shared_downs, strict=True):
                sh_out = sh_out + sd(F.silu(sg(sh_in)) * su(sh_in))
        out = out + sh_out

        if torch.is_grad_enabled():
            if self._token_mask is None:
                stat_counts = counts
            else:
                valid = self._token_mask.reshape(-1).bool()
                stat_counts = torch.bincount(
                    exp_ids.reshape(B * L, self.topk)[valid].reshape(-1), minlength=self.n_experts
                )
            if self._acc_counts is None:
                self._acc_counts = stat_counts.detach().clone()
            else:
                self._acc_counts = self._acc_counts + stat_counts.detach()

        return out.view(B, L, d).to(x.dtype)

    def update_bias(self, expert_counts: torch.Tensor, lr: float = 1e-3) -> None:
        avg = expert_counts.float().mean()
        adjust = (expert_counts.float() - avg) / (avg + 1e-8)
        self.e_bias.data -= lr * adjust
