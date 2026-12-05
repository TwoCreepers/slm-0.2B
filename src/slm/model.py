"""SLM 组装：字节嵌入 + 前端编码器（滑窗+下采样） + Loop 主层 + 后端解码器（上采样+滑窗） + 分类头。"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import DownsampleAttention, SlidingWindowAttention, UpsampleAttention
from .loop import LoopBlock
from .rope import RoPE


class SLM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.embed = nn.Embedding(cfg.vocab_size, d)
        self.rope_byte = RoPE(cfg.rope_dim, cfg.rope_base, cfg.max_len)
        self.front_swa = SlidingWindowAttention(cfg)
        self.back_swa = SlidingWindowAttention(cfg)
        self.downs = nn.ModuleList([DownsampleAttention(cfg) for _ in range(cfg.n_down)])
        self.ups = nn.ModuleList([UpsampleAttention(cfg) for _ in range(cfg.n_down)])
        self.loop = LoopBlock(cfg)
        if cfg.tie_embedding:
            self.head = None  # 复用 embed.weight
        else:
            self.head = nn.Linear(d, cfg.vocab_size, bias=False)

    def forward(self, tokens, return_exits=False):
        B, L = tokens.shape
        x = self.embed(tokens.long())  # (B, L, d)
        x = x + self.front_swa(x, self.rope_byte)  # 前端因果滑窗（残差）
        for down in self.downs:
            x = down(x)  # 下采样，变长度，无残差
        # 初始 n 条流 = 复制 patch 表征
        n = self.cfg.mhc_n
        x_flows = x.unsqueeze(2).expand(-1, -1, n, -1)  # (B, L', n, d)
        exits = None
        if return_exits:
            x_flows, exits = self.loop(x_flows, return_exits=True)
        else:
            x_flows = self.loop(x_flows)
        x = x_flows.mean(dim=2)  # (B, L', d) 汇聚 n 流（后续可改 pre_mix）
        for up in self.ups:
            x = up(x)  # 上采样
        x = x + self.back_swa(x, self.rope_byte)  # 后端因果滑窗（残差）
        logits = F.linear(x, self.embed.weight) if self.head is None else self.head(x)
        if return_exits:
            return logits, exits
        return logits
