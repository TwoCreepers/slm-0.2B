"""SLM 组装：字节嵌入 + 前端编码器（滑窗+下采样） + Loop 主层 + 后端解码器（上采样+滑窗） + 分类头。"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import DownsampleAttention, SlidingWindowAttention, UpsampleAttention
from .loop import LoopBlock
from .norm import RMSNorm
from .rope import RoPE


class SLM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        if cfg.decode_flow_mix not in ("mhc", "mean"):
            raise ValueError(f"decode_flow_mix 只能是 mhc / mean，实际 {cfg.decode_flow_mix!r}")
        self.cfg = cfg
        d = cfg.d_model
        self.embed = nn.Embedding(cfg.vocab_size, d)
        # 默认 N(0,1) 的 embedding 直接当输出头（tie_embedding）时，640 维内积会把
        # logits 尺度推到几十（初始 CE 600+）。GPT-2 风格的小初始化让 logits ~O(1)。
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)
        self.rope_byte = RoPE(cfg.rope_dim, cfg.rope_base, cfg.max_len)
        self.front_swa = SlidingWindowAttention(cfg)
        self.back_swa = SlidingWindowAttention(cfg)
        self.downs = nn.ModuleList([DownsampleAttention(cfg) for _ in range(cfg.n_down)])
        self.ups = nn.ModuleList([UpsampleAttention(cfg) for _ in range(cfg.n_down)])
        self.loop = LoopBlock(cfg)
        # 输出头前归一化：byte_ctx 与上采样输出相加后带 DC 偏移，不归一化会让 logits
        # 尺度到几百（CE 初始 600+），这里统一压回单位 RMS。
        self.final_norm = RMSNorm(d)
        # byte_ctx 跳跃连接的 per-channel 门控：sigmoid 到 (0,1)，初值 2.0 -> 0.88，
        # 既接近「全量 skip」（patch 内字节上下文是必需信息），又给模型往下调的空间；
        # 训练后看这条向量的分布，就能知道各通道对 skip 的依赖程度（诊断用）。
        self.byte_gate = nn.Parameter(torch.full((d,), 2.0))
        if cfg.tie_embedding:
            self.head = None  # 复用 embed.weight
        else:
            self.head = nn.Linear(d, cfg.vocab_size, bias=False)
            nn.init.normal_(self.head.weight, mean=0.0, std=0.02)

    def encode_with_ctx(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """token ids -> (patch 流 (B, Lp, n, d), byte 级上下文 (B, L, d))。

        byte_ctx 是前端因果滑窗的输出，位置 i 只依赖 token <= i，解码时作为 skip
        拼回去，让 patch 内字节也有因果的局部上下文。
        """
        x = self.embed(tokens.long())  # (B, L, d)
        x = x + self.front_swa(x, self.rope_byte)  # 前端因果滑窗（残差）
        byte_ctx = x
        for down in self.downs:
            x = down(x)  # 下采样，变长度，无残差
        n = self.cfg.mhc_n
        return x.unsqueeze(2).expand(-1, -1, n, -1), byte_ctx  # (B, L', n, d), (B, L, d)

    def encode(self, tokens: torch.Tensor) -> torch.Tensor:
        """token ids -> 主层输入的 n 条 patch 流 (B, Lp, n, d)。"""
        return self.encode_with_ctx(tokens)[0]

    def decode(self, x_flows: torch.Tensor, byte_ctx: torch.Tensor | None = None) -> torch.Tensor:
        """patch 流 -> byte logits（校准/推理可对任意 loop 深度的状态解码）。

        关键：patch 级表示右移一个 patch 再上采样。patch g 的表示由 patch g 内全部
        字节（含未来）汇聚而来，若直接解码 patch g 的字节就会「偷看答案」；右移后
         patch g 的字节只由 patch g-1 及更早的表示决定，字节级局部上下文由 byte_ctx
        和后端因果滑窗提供，整条链路严格因果。

        n 条残差流怎么汇聚由 cfg.decode_flow_mix 决定：默认复用主层 mHC 的 H_pre
        （n->1 映射），取「下一步循环」所属分组；mean 则退化成算术平均。
        """
        if self.cfg.decode_flow_mix == "mhc":
            # H_pre 就是主层每步把 n 流拼成 layer 输入的那个映射，解码读到的组合与
            # 「下一步主层会看到的」一致；用下一步的分组，早退时也能保持深度语义连续。
            group = self.cfg.loop_group_of(min(self.loop.loops_used, self.cfg.max_loop - 1), "mhc")
            x = self.loop.mhc.pre_mix(x_flows, group)  # (B, L', d)
        else:
            x = x_flows.mean(dim=2)  # (B, L', d) 算术平均
        x = F.pad(x[:, :-1], (0, 0, 1, 0))  # patch g <- patch g-1
        for up in self.ups:
            x = up(x)  # 上采样
        if byte_ctx is not None:
            gate = torch.sigmoid(self.byte_gate).to(x.dtype)  # (d,) 逐通道
            x = x + gate * byte_ctx
        x = x + self.back_swa(x, self.rope_byte)  # 后端因果滑窗（残差）
        x = self.final_norm(x)
        return F.linear(x, self.embed.weight) if self.head is None else self.head(x)

    def forward(self, tokens, return_exits=False, loop_steps=None, early_exit=False, exit_threshold=0.5):
        x_flows, byte_ctx = self.encode_with_ctx(tokens)
        exits = None
        if return_exits:
            x_flows, exits = self.loop(x_flows, return_exits=True, steps=loop_steps)
        else:
            x_flows = self.loop(x_flows, steps=loop_steps, early_exit=early_exit, exit_threshold=exit_threshold)
        logits = self.decode(x_flows, byte_ctx)
        if return_exits:
            return logits, exits
        return logits
