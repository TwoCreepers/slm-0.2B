"""SLMConfig：模型 + 训练超参，支持 dict/json 序列化（断点续炼时随 ckpt 存副本）。"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class SLMConfig:
    # ---- 词表 / 数据 ----
    vocab_size: int = 259            # 256 字节 + BOS/EOS/PAD
    max_len: int = 8192              # byte，=16 的倍数（patch 对齐）
    # ---- 维度 ----
    d_model: int = 640
    rope_dim: int = 64
    rope_base: float = 10000.0       # 前端/后端（byte 分辨率）
    rope_base_main: float = 10000.0  # 主层（patch 分辨率），建议 /16 起步扫
    # ---- 滑窗 ----
    swa_window: int = 8              # 因果，self+前7，可跨 patch
    # ---- 下/上采样 ----
    down_factor: int = 4
    n_down: int = 2                  # patch = 16 byte
    # ---- 主层 Loop ----
    n_heads: int = 4
    n_kv_heads: int = 2              # q:k = 2:1 GQA
    max_loop: int = 16
    min_loop: int = 1
    mhc_n: int = 2                   # mHC 并行残差流数
    attn_loop_group_boundaries: tuple[int, ...] = (2, 5, 10, 16)
    mhc_loop_group_boundaries: tuple[int, ...] = (2, 5, 10, 16)
    # ---- MoE ----
    n_experts: int = 128
    n_shared: int = 1
    m_exp: int = 768                 # 0.2B 目标
    moe_topk: int = 8
    moe_gate: str = "sqrtsoftplus"
    # ---- 输出 ----
    tie_embedding: bool = True
    # ---- 训练 ----
    data_dir: str = "data"
    batch_size: int = 4
    grad_accum_steps: int = 1
    seed: int = 42
    max_grad_norm: float = 1.0
    use_checkpoint: bool = True         # Loop 每步激活重算（省显存）
    exit_lambda: float = 1e-3
    log_every: int = 50              # TensorBoard 刷日志步数
    lr: float = 3e-4
    weight_decay: float = 0.1
    warmup_steps: int = 1000
    max_steps: int = 100000
    min_lr: float = 0.0
    amp_dtype: str = "bfloat16"      # bf16，无需 grad scaler
    ckpt_dir: str = "checkpoints"
    keep_last_k: int = 3             # 滚动检查点，只留最近 k 个
    save_config_copy: bool = True    # ckpt 同目录存 config 副本

    @property
    def patch_size(self) -> int:
        return self.down_factor ** self.n_down

    def loop_group_of(self, step: int, which: str = "attn") -> int:
        """循环步 step（0-based）属于哪个解耦分组。"""
        b = self.attn_loop_group_boundaries if which == "attn" else self.mhc_loop_group_boundaries
        for g, end in enumerate(b):
            if step < end:
                return g
        return len(b) - 1

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["attn_loop_group_boundaries"] = list(self.attn_loop_group_boundaries)
        d["mhc_loop_group_boundaries"] = list(self.mhc_loop_group_boundaries)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "SLMConfig":
        d = dict(d)
        d["attn_loop_group_boundaries"] = tuple(d["attn_loop_group_boundaries"])
        d["mhc_loop_group_boundaries"] = tuple(d["mhc_loop_group_boundaries"])
        return cls(**d)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "SLMConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
