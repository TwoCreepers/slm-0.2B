"""Loop Transformer：单 block 循环 + mHC + step embedding + 自适应退出。"""
from __future__ import annotations

import torch
import torch.nn as nn

from .attention import MainAttention
from .mhc import MHC
from .moe import MoE
from .norm import RMSNorm
from .rope import RoPE


class LoopBlock(nn.Module):
    """主层：mHC 多流状态 + 单 block（attention+MoE）循环 max_loop 步，逐 token 自适应退出。"""

    def __init__(self, cfg):
        super().__init__()
        d = cfg.d_model
        self.cfg = cfg
        n_attn = len(cfg.attn_loop_group_boundaries)
        n_mhc = len(cfg.mhc_loop_group_boundaries)
        self.attn = MainAttention(cfg, n_attn)
        self.moe = MoE(cfg)
        self.mhc = MHC(cfg, n_mhc)
        self.moe_norm = RMSNorm(d)
        # step embedding（区分第几步循环）
        self.step_emb = nn.Parameter(torch.zeros(cfg.max_loop, d))
        # 自适应退出：exit_head 作用在残差前特征，逐 token
        self.exit_head = nn.Linear(d, 1, bias=False)
        self.exit_emb = nn.Parameter(torch.zeros(cfg.max_loop))
        # 主层 RoPE（patch 级位置）
        self.rope_main = RoPE(cfg.rope_dim, cfg.rope_base_main, cfg.max_len // cfg.patch_size)

    def forward(self, x_flows, return_exits=False):
        # x_flows: (B, L, n, d)，L 为 patch 数
        exits: list[torch.Tensor] = []
        for t in range(self.cfg.max_loop):
            g_attn = self.cfg.loop_group_of(t, "attn")
            g_mhc = self.cfg.loop_group_of(t, "mhc")
            z = self.mhc.pre_mix(x_flows, g_mhc)  # n 流汇聚 -> (B,L,d)
            z = z + self.step_emb[t]
            z = z + self.attn(z, g_attn, self.rope_main)  # attention 子层（内部 norm）
            f = self.moe(self.moe_norm(z))  # moe 子层（残差前特征）
            z = z + f
            exit_logit = self.exit_head(f).squeeze(-1) + self.exit_emb[t]  # (B,L)
            exits.append(exit_logit)
            x_flows = self.mhc.step(x_flows, z, g_mhc)  # mHC 递推
        if return_exits:
            return x_flows, exits
        return x_flows
