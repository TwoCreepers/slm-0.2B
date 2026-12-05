"""Loop Transformer：单 block 循环 + mHC + step embedding + 自适应退出（可 checkpoint 重算激活）。"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .attention import MainAttention
from .mhc import MHC
from .moe import MoE
from .norm import RMSNorm
from .rope import RoPE


class LoopBlock(nn.Module):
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
        self.step_emb = nn.Parameter(torch.zeros(cfg.max_loop, d))
        self.exit_head = nn.Linear(d, 1, bias=False)
        self.exit_emb = nn.Parameter(torch.zeros(cfg.max_loop))
        self.rope_main = RoPE(cfg.rope_dim, cfg.rope_base_main, cfg.max_len // cfg.patch_size)

    def _block_fn(self, z, g_attn):
        """attention + moe 子层（checkpoint 重算目标）。返回 (z, 残差前特征 f)。"""
        z = z + self.attn(z, g_attn, self.rope_main)
        f = self.moe(self.moe_norm(z))
        z = z + f
        return z, f

    def forward(self, x_flows, return_exits=False):
        exits: list[torch.Tensor] = []
        for t in range(self.cfg.max_loop):
            g_attn = self.cfg.loop_group_of(t, "attn")
            g_mhc = self.cfg.loop_group_of(t, "mhc")
            z = self.mhc.pre_mix(x_flows, g_mhc)
            z = z + self.step_emb[t]
            if self.cfg.use_checkpoint and z.requires_grad:
                z, f = checkpoint(self._block_fn, z, g_attn, use_reentrant=False)
            else:
                z, f = self._block_fn(z, g_attn)
            exit_logit = self.exit_head(f).squeeze(-1) + self.exit_emb[t]
            exits.append(exit_logit)
            x_flows = self.mhc.step(x_flows, z, g_mhc)
        if return_exits:
            return x_flows, exits
        return x_flows
