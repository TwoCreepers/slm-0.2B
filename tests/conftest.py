"""pytest 公共夹具：小模型配置工厂 + 设备选择 + 固定随机种子。"""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from slm.config import SLMConfig

CUDA = torch.cuda.is_available()


def build_small_cfg(**overrides) -> SLMConfig:
    """小模型配置：d=64、4 头（head_dim=16）、8 专家、patch=16、max_len=128，几秒内跑完。"""
    cfg = SLMConfig()
    cfg.d_model, cfg.n_heads, cfg.n_kv_heads = 64, 4, 2
    cfg.rope_dim = 16  # = head_dim，测试用不着更长的旋转
    cfg.n_experts, cfg.m_exp, cfg.moe_topk = 8, 64, 2
    cfg.moe_capacity_factor = 10.0  # 测试里几乎不触发容量丢弃，专门测丢弃的用例自己调小
    cfg.max_len, cfg.max_loop, cfg.swa_window = 128, 2, 8
    cfg.attn_loop_group_boundaries = (1, 2)
    cfg.mhc_loop_group_boundaries = (1, 2)
    for key, value in overrides.items():
        if not hasattr(cfg, key):
            raise AttributeError(f"SLMConfig 没有字段 {key}")
        setattr(cfg, key, value)
    return cfg


@pytest.fixture(autouse=True)
def _seed() -> None:
    """每个用例固定种子，--randomly 之类的插件不影响可复现性。"""
    torch.manual_seed(0)


@pytest.fixture
def make_cfg() -> Callable[..., SLMConfig]:
    """小配置工厂：make_cfg(max_loop=4) 这样按需覆盖字段。"""
    return build_small_cfg


@pytest.fixture
def device() -> str:
    return "cuda" if CUDA else "cpu"
