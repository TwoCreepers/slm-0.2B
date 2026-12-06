"""MoE：128 专家（topk 路由）+ n_shared 个共享专家，sqrtsoftplus 门控 + DeepSeek 偏置负载均衡（无 aux loss）。

专家计算用「按专家分组 + padding 成 (E, max_n, ·) 一次 bmm」，计算 dtype 跟随 autocast（bf16 训练），
路由分数保持 fp32、输出累加保持 fp32。三组专家权重由 LoopBlock 每轮循环 cast 一次（expanded_weights），
避免 16 步各存一份 bf16 副本（188.7M 参数 ×2B ×16 ≈ 6GB）。
实测（4050 6GB, N=2048 token）：老的 Triton fused 前向 74.4ms，分组 bmm fp32 43ms、bf16 31ms。
"""

from __future__ import annotations

import math
from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F


def sqrtsoftplus(x: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(F.softplus(x))


def group_slot(expert_sorted: torch.Tensor, offsets: torch.Tensor, device) -> torch.Tensor:
    """k 个 (token, expert) 对 -> 该对在其专家内的序号（从 0 开始）。

    expert 已按升序排好，所以 offsets[expert] 一次 gather 即可，
    省掉两次 repeat_interleave + arange(E)。
    """
    rows = torch.arange(expert_sorted.numel(), device=device)
    return rows - offsets[expert_sorted]


def moe_experts(
    flat: torch.Tensor,
    weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    sorted_tok: torch.Tensor,
    sorted_w: torch.Tensor,
    expert_sorted: torch.Tensor,
    slot: torch.Tensor,
    cap: int,
) -> torch.Tensor:
    """分组 bmm：每个专家开 cap 个槽位 + 1 个「垃圾槽」，一次算完全部专家。

    容量路由：slot 超过 cap 的 (token, expert) 对写进第 cap 号槽位（每专家共用），
    它的权重被置 0，所以输出被丢弃。这样 index 长度恒为 N*K、X 形状恒为 E*(cap+1)，
    整个函数没有任何依赖数据的形状，可以交给 torch.compile。
    weights 是已经 view 成 (E,d,m)/(E,m,d) 且 cast 到计算 dtype 的三组权重。
    """
    w_gate, w_up, w_down = weights
    E, d, m = w_gate.shape
    N = flat.shape[0]
    bad = slot >= cap
    idx = expert_sorted * (cap + 1) + torch.where(bad, slot.new_full((), cap), slot)
    X = torch.zeros(E * (cap + 1), d, device=flat.device, dtype=flat.dtype)
    X.index_copy_(0, idx, flat[sorted_tok])
    X = X.view(E, cap + 1, d)
    h = F.silu(torch.bmm(X, w_gate)) * torch.bmm(X, w_up)  # (E, max_n, m)
    o = torch.bmm(h, w_down).reshape(-1, d)[idx]  # (k, d)
    w_eff = sorted_w * (~bad).to(sorted_w.dtype)  # 超容量的对被丢弃
    # topk 个专家输出相加放 fp32，别用 bf16 舍入
    out = torch.zeros(N, d, device=flat.device, dtype=torch.float32)
    out.index_add_(0, sorted_tok, o.float() * w_eff.unsqueeze(-1).float())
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
        self.capacity_factor = cfg.moe_capacity_factor
        # cap 必须是模型常量（不能随输入长度变），否则截断输入会改变丢弃决策、破坏因果性
        max_patches = cfg.max_len // (cfg.down_factor**cfg.n_down)
        self.cap = max(1, math.ceil(max_patches * cfg.moe_topk / cfg.n_experts * cfg.moe_capacity_factor))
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
        self._n_dropped: torch.Tensor | None = None  # 容量路由丢弃的对数（累计）
        self._n_pairs: int | None = None  # 累计的路由对数（分母）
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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, torch.Tensor]:
        """路由：返回 (sorted_tok, sorted_w, expert_sorted, slot, cap, counts)。

        分数用 fp32 算。cap 由 N/K/E/capacity_factor 决定，与数据无关，所以没有 GPU->CPU 同步，
        整个 MoE 的形状也是静态的。
        """
        scores = sqrtsoftplus(self.gate(flat.float()) + self.e_bias)
        topk_scores, topk_idx = torch.topk(scores, self.topk, dim=-1)
        topk_scores = topk_scores / topk_scores.sum(-1, keepdim=True)
        K = self.topk
        exp_ids = topk_idx.reshape(-1)
        w = topk_scores.reshape(-1)
        # 必须稳定排序：容量裁剪依赖同专家内 token 的先后次序（token 小的先占槽位），
        # 否则截断输入会得到不同的丢弃决策、破坏因果性。
        _, order = exp_ids.sort(stable=True)
        sorted_tok = order // K  # 位置 p 对应 token p//K，省一次 arange+repeat_interleave
        sorted_w = w[order]
        expert_sorted = exp_ids[order]
        counts = torch.bincount(exp_ids, minlength=self.n_experts)
        offsets = counts.cumsum(0) - counts  # 前缀和起点，省掉 cat+zeros
        slot = group_slot(expert_sorted, offsets, flat.device)
        return sorted_tok, sorted_w, expert_sorted, slot, self.cap, counts

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # pyright: ignore[reportIncompatibleMethodOverride]
        B, L, d = x.shape
        flat = x.reshape(B * L, d)  # 计算 dtype 跟 autocast 走：bf16 训练走 tensor core
        sorted_tok, sorted_w, expert_sorted, slot, cap, counts = self._route(flat)
        weights = self._prepared if self._prepared is not None else self.expanded_weights(flat.dtype)
        out = moe_experts(flat, weights, sorted_tok, sorted_w, expert_sorted, slot, cap)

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
            n_bad = (slot >= cap).sum().detach()
            self._n_dropped = n_bad if self._n_dropped is None else self._n_dropped + n_bad
            self._n_pairs = sorted_tok.numel() if self._n_pairs is None else self._n_pairs + sorted_tok.numel()
            if self._token_mask is None:
                stat_counts = counts
            else:
                pair_valid = self._token_mask.reshape(-1).bool()[sorted_tok]
                stat_counts = torch.bincount(expert_sorted[pair_valid], minlength=self.n_experts)
            if self._acc_counts is None:
                self._acc_counts = stat_counts.detach().clone()
            else:
                self._acc_counts = self._acc_counts + stat_counts.detach()

        return out.view(B, L, d).to(x.dtype)

    @property
    def dropped_rate(self) -> float:
        """容量路由丢弃比例（自上次 reset_dropped 起）。会触发一次同步，只在记日志时调。"""
        if self._n_dropped is None or self._n_pairs in (None, 0):
            return 0.0
        return float(self._n_dropped) / self._n_pairs

    def reset_dropped(self) -> None:
        self._n_dropped = None
        self._n_pairs = None

    def update_bias(self, expert_counts: torch.Tensor, lr: float = 1e-3) -> None:
        avg = expert_counts.float().mean()
        adjust = (expert_counts.float() - avg) / (avg + 1e-8)
        self.e_bias.data -= lr * adjust
