"""MoE：128 专家（topk 路由）+ n_shared 个共享专家，sqrtsoftplus 门控 + DeepSeek 偏置负载均衡（无 aux loss）。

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


class _MoEFused(torch.autograd.Function):
    """MoE 融合前向（Triton）+ 分组反向（PyTorch）。

    前向只跑 Triton kernel（快）；反向按专家分组重算 h/o，避免保存每层
    (N*topk, m) 的中间张量（16 层循环下约 400MB）。门控权重 sorted_w 也
    走 autograd，所以 gate 也能拿到梯度。
    """

    @staticmethod
    def forward(ctx, x, w_gate, w_up, w_down, offsets, sorted_tok, sorted_w):
        d = x.shape[1]
        m = w_gate.shape[2]
        out = torch.zeros(x.shape[0], d, device=x.device, dtype=torch.float32)
        moe_fused(x, w_gate, w_up, w_down, out, offsets, sorted_tok, sorted_w, d, m)
        ctx.save_for_backward(x, w_gate, w_up, w_down, offsets, sorted_tok, sorted_w)
        return out

    @staticmethod
    def backward(ctx, *grad_outputs):
        (dout,) = grad_outputs
        x, w_gate, w_up, w_down, offsets, sorted_tok, sorted_w = ctx.saved_tensors
        E, d, m = w_gate.shape
        counts = offsets[1:] - offsets[:-1]  # (E,)
        max_n = int(counts.max()) if counts.numel() else 0
        if max_n == 0:
            z = torch.zeros_like
            return z(x), z(w_gate), z(w_up), z(w_down), None, None, z(sorted_w)

        # 把各专家的 token 放进 (E, max_n, ·) 的 padding 槽位，一次 bmm 处理全部专家，
        # 避免 128 次 Python 循环。padding 槽位的 X/W/DO 为 0，梯度贡献天然为 0。
        k = sorted_tok.numel()
        rows = torch.arange(k, device=x.device)
        expert = torch.repeat_interleave(torch.arange(E, device=x.device), counts)  # (k,)
        pos = rows - offsets[:-1].repeat_interleave(counts)  # 行在专家内的位置
        flat_idx = expert * max_n + pos

        X = torch.zeros(E * max_n, d, device=x.device, dtype=x.dtype)
        X.index_copy_(0, flat_idx, x[sorted_tok])
        W = torch.zeros(E * max_n, device=x.device, dtype=sorted_w.dtype)
        W.index_copy_(0, flat_idx, sorted_w)
        DO = torch.zeros(E * max_n, d, device=x.device, dtype=x.dtype)
        DO.index_copy_(0, flat_idx, dout[sorted_tok])
        X = X.view(E, max_n, d)
        W = W.view(E, max_n)
        DO = DO.view(E, max_n, d)

        g = torch.bmm(X, w_gate)  # (E, max_n, m)
        u = torch.bmm(X, w_up)
        sig = torch.sigmoid(g)
        h = sig * g * u  # silu(g) * u
        o = torch.bmm(h, w_down)  # (E, max_n, d)
        d_sorted_w = (DO * o).sum(-1).reshape(-1)[flat_idx]

        do_w = DO * W.unsqueeze(-1)
        dw_down = torch.bmm(h.transpose(1, 2), do_w)  # (E, m, d)
        dh = torch.bmm(DO, w_down.transpose(1, 2)) * W.unsqueeze(-1)  # (E, max_n, m)
        du = dh * (sig * g)
        dg = dh * u * (sig * (1 + g * (1 - sig)))  # silu'(g)
        dw_gate = torch.bmm(X.transpose(1, 2), dg)  # (E, d, m)
        dw_up = torch.bmm(X.transpose(1, 2), du)
        dx_local = torch.bmm(dg, w_gate.transpose(1, 2)) + torch.bmm(du, w_up.transpose(1, 2))

        dx = torch.zeros_like(x)
        dx.index_add_(0, sorted_tok, dx_local.reshape(-1, d)[flat_idx])
        return dx, dw_gate, dw_up, dw_down, None, None, d_sorted_w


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
        # 共享专家：n_shared 个，每个 token 都过全部共享专家（无门控），输出累加。
        if cfg.n_shared < 1:
            raise ValueError(f"n_shared 必须 >= 1，实际 {cfg.n_shared}")
        self.n_shared = cfg.n_shared
        self.shared_gates = nn.ModuleList([nn.Linear(d, self.m_exp, bias=False) for _ in range(self.n_shared)])
        self.shared_ups = nn.ModuleList([nn.Linear(d, self.m_exp, bias=False) for _ in range(self.n_shared)])
        self.shared_downs = nn.ModuleList([nn.Linear(self.m_exp, d, bias=False) for _ in range(self.n_shared)])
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

        E = self.n_experts
        out = _MoEFused.apply(
            flat,
            self.w_gate.view(E, d, self.m_exp),
            self.w_up.view(E, d, self.m_exp),
            self.w_down.view(E, self.m_exp, d),
            offsets,
            sorted_tok,
            sorted_w,
        )

        sh_out = torch.zeros_like(out)
        for sg, su, sd in zip(self.shared_gates, self.shared_ups, self.shared_downs, strict=True):
            sh_out = sh_out + sd(F.silu(sg(flat)) * su(flat))
        out = out + sh_out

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
