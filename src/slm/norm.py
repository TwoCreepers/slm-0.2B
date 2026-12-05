"""RMSNorm：复用 torch 内置实现。

- RMSNorm = torch.nn.RMSNorm（elementwise_affine=True 时带可学习 gain）。
- rms_norm_no_gain = torch.nn.functional.rms_norm(weight=None)，用于 q/k 二次归一化。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.nn import RMSNorm  # noqa: F401  # re-export torch 内置

__all__ = ["RMSNorm", "rms_norm_no_gain"]


def rms_norm_no_gain(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """无 gain 的 RMS 归一化（q/k 二次归一化用）。"""
    return F.rms_norm(x, (x.shape[-1],), None, eps)
