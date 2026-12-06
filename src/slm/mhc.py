"""mHC：Manifold-Constrained Hyper-Connections（DeepSeek arXiv:2512.24880）。

n 条并行残差流 + 三个可学习映射（按循环分组解耦）：
  - H_pre  ：n 流汇聚成 layer 输入（softmax 归一化权重）；
  - H_post ：layer 输出分发回 n 流；
  - H_res  ：n 流间横向混合，投影到双随机流形（Sinkhorn），保恒等路径。
递推：x_{t+1} = H_res·x_t + H_post·F(H_pre·x_t)。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def doubly_stochastic(W: torch.Tensor, iters: int = 5) -> torch.Tensor:
    """把 (n,n) 实矩阵投影到双随机流形（Sinkhorn 迭代，固定步数）。"""
    W = torch.exp(W)
    for _ in range(iters):
        W = W / W.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        W = W / W.sum(dim=-2, keepdim=True).clamp_min(1e-8)
    return W


class MHC(nn.Module):
    """n 条并行残差流的 mHC 连接。"""

    def __init__(self, cfg, n_groups: int):
        super().__init__()
        self.n = cfg.mhc_n
        self.n_groups = n_groups
        self.pre_raw = nn.Parameter(torch.zeros(n_groups, self.n))
        # H_post 初值必须各流不同：若 post 各流相同、res 初始≈I，且 n 条流的初值相同，
        # 则 x_{t+1} = H_res·x_t + H_post·F(...) 会永远保持各流相同（res 行和为 1，
        # 同值混合仍是同值），所有 mHC 参数的梯度也恒对称 —— mHC 退化成普通残差，
        # 42k 步实测：pre_raw 始终为 0、post 各流始终相等、各流差值恒为 0。
        # 这里按流指数递增初始化（rate=0.2 -> n=2 时 (0.45, 0.55)），只打破对称、不改总尺度。
        rate = 0.2
        weight = torch.exp(rate * torch.arange(self.n, dtype=torch.float32))
        self.post = nn.Parameter((weight / weight.sum()).unsqueeze(0).repeat(n_groups, 1))
        # 初始 res 接近单位阵：exp(eye*4) 对角 >> 非对角，Sinkhorn 后 ≈ I（即初始≈标准残差）
        self.res_raw = nn.Parameter(torch.eye(self.n).unsqueeze(0).repeat(n_groups, 1, 1) * 4.0)

    def pre_mix(self, x_flows: torch.Tensor, group_idx: int) -> torch.Tensor:
        """x_flows:(B,L,n,d) -> z:(B,L,d)，n 流汇聚成 layer 输入。"""
        pre = F.softmax(self.pre_raw[group_idx], dim=-1)  # (n,)
        return torch.einsum("blnd,n->bld", x_flows, pre)

    def step(self, x_flows: torch.Tensor, f_out: torch.Tensor, group_idx: int) -> torch.Tensor:
        """x_{t+1} = H_res·x_t + H_post·f_out。x_flows:(B,L,n,d), f_out:(B,L,d)。"""
        res = doubly_stochastic(self.res_raw[group_idx])  # (n,n)
        post = self.post[group_idx]  # (n,)
        res_term = torch.einsum("blnd,mn->blmd", x_flows, res)
        post_term = torch.einsum("bld,n->blnd", f_out, post)
        return res_term + post_term
