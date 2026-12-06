"""chat 客户端端到端（随机权重）：两轮生成跑通，统计字段合理。"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from slm.chat import build_ids, decode, generate, load_model

REPO_CONFIG = Path(__file__).resolve().parent.parent / "config" / "config.toml"


@pytest.mark.slow
def test_two_turn_generation(device: str) -> None:
    if device != "cuda":
        pytest.skip("用真实配置（208M 参数）生成，CPU 上太慢")
    model, cfg = load_model(None, str(REPO_CONFIG), device)
    turns = [("user", "你好，请用一句话介绍你自己。")]
    out, stats = generate(model, build_ids(turns), max_new=8, temperature=0.8, top_p=0.9, device=device)
    assert isinstance(decode(out), str)
    assert stats["tok_per_s"] > 0
    assert 0 < stats["avg_loops"] <= cfg.max_loop
    turns += [("assistant", decode(out)), ("user", "再写一句。")]
    out2, stats2 = generate(model, build_ids(turns), max_new=8, temperature=0.8, top_p=0.9, device=device)
    assert isinstance(decode(out2), str)
    assert stats2["tokens"] <= 8
    if device == "cuda":
        assert torch.cuda.max_memory_allocated() < 6e9

