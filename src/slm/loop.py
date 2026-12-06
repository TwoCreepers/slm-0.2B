"""Loop Transformer：单 block 循环 + mHC + step embedding + 自适应退出（可 checkpoint 重算激活）。"""

from __future__ import annotations

from collections.abc import Callable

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
        self._compiled_block: Callable[..., tuple[torch.Tensor, torch.Tensor]] | None = None
        self._loops_used = cfg.max_loop
        self.track_flow_diff = False  # 训练循环只在要记日志的步打开（要一次 GPU 同步）
        self._flow_diff: float | None = None

    @property
    def loops_used(self) -> int:
        """上一次 forward 实际跑了几步（早退时小于 max_loop）。"""
        return self._loops_used

    @property
    def flow_diff(self) -> float | None:
        """最近一次 forward 的 n 流差异（track_flow_diff=True 时才有值）；n=1 恒为 0。

        诊断 mHC 是否真的分化：如果训练中它单调趋近 0，说明各流又塌回同一份拷贝，
        mHC 就等于普通残差（历史上就是这个 bug，42k 步实测恒为 0）。
        """
        return self._flow_diff

    def compile_block(self, mode: str = "max-autotune-no-cudagraphs") -> None:
        """只编译单次循环：循环控制留在 Python 层，这样步数可以动态变（早退/深度调度）。"""
        object.__setattr__(self, "_compiled_block", torch.compile(self._block_fn, mode=mode, dynamic=True))

    def _block_fn(self, z, g_attn):
        """attention + moe 子层（checkpoint 重算目标）。返回 (z, 残差前特征 f)。"""
        z = z + self.attn(z, g_attn, self.rope_main)
        f = self.moe(self.moe_norm(z))
        z = z + f
        return z, f

    def forward(
        self,
        x_flows,
        return_exits=False,
        steps=None,
        collect_states=False,
        early_exit=False,
        exit_threshold=0.5,
    ):
        total = self.cfg.max_loop if steps is None else steps
        total = max(1, min(int(total), self.cfg.max_loop))
        self._loops_used = total
        block = self._compiled_block or self._block_fn
        exits: list[torch.Tensor] = []
        states: list[torch.Tensor] = []
        feats: list[torch.Tensor] = []
        # 专家权重每轮循环只 cast 一次：否则 16 步各存一份 bf16 副本（≈6GB）
        self.moe.set_prepared_weights(self.moe.expanded_weights(x_flows.dtype))
        try:
            return self._run_loop(
                x_flows,
                block,
                total,
                return_exits=return_exits,
                collect_states=collect_states,
                early_exit=early_exit,
                exit_threshold=exit_threshold,
                exits=exits,
                states=states,
                feats=feats,
            )
        finally:
            self.moe.set_prepared_weights(None)

    def _run_loop(
        self,
        x_flows,
        block,
        total: int,
        *,
        return_exits: bool,
        collect_states: bool,
        early_exit: bool,
        exit_threshold: float,
        exits: list[torch.Tensor],
        states: list[torch.Tensor],
        feats: list[torch.Tensor],
    ):
        """真正的循环体（拆出来是为了让 prepared 权重的清理走 finally）。"""
        for t in range(total):
            g_attn = self.cfg.loop_group_of(t, "attn")
            g_mhc = self.cfg.loop_group_of(t, "mhc")
            z = self.mhc.pre_mix(x_flows, g_mhc)
            z = z + self.step_emb[t]
            if self.cfg.use_checkpoint and z.requires_grad:
                z, f = checkpoint(block, z, g_attn, use_reentrant=False)
            else:
                z, f = block(z, g_attn)
            if return_exits:
                exits.append(self.exit_head(f).squeeze(-1) + self.exit_emb[t])
            x_flows = self.mhc.step(x_flows, z, g_mhc)
            if early_exit:
                # 只看最后一个 patch 位置：它决定当前要生成的字节。概率超过阈值即提前退出。
                p = torch.sigmoid(self.exit_head(f[:, -1]).squeeze(-1) + self.exit_emb[t])
                if float(p.min()) > exit_threshold:
                    self._loops_used = t + 1
                    break
            if collect_states:
                states.append(x_flows)
                feats.append(f)
        if self.track_flow_diff:
            with torch.no_grad():
                self._flow_diff = float((x_flows - x_flows.mean(dim=2, keepdim=True)).abs().max())
        if collect_states:
            return x_flows, states, feats, exits
        if return_exits:
            return x_flows, exits
        return x_flows
