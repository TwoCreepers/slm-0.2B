"""因果性回归：截断输入与完整输入在同一位置的 logits 必须一致（不能偷看未来）。"""

from __future__ import annotations

import pytest
import torch

from slm.model import SLM


@pytest.mark.parametrize("cut", [32, 64, 96])
def test_truncated_matches_full(make_cfg, device, cut: int) -> None:
    cfg = make_cfg(swa_window=32, max_loop=4)  # 窗口跨 patch，最严格
    model = SLM(cfg).to(device).eval()
    tokens = torch.randint(1, 256, (1, cfg.max_len), device=device)
    with torch.no_grad():
        full = model(tokens)
        short = model(tokens[:, :cut])
    diff = (full[0, cut - 1] - short[0, cut - 1]).abs().max().item()
    assert diff < 1e-4, f"位置 {cut - 1} 泄漏了未来信息：max|diff|={diff:.3e}"

