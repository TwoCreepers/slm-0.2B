"""SLM 组装层回归：byte 门控、解码流汇聚、共享专家参数量、loop 步数记录。"""

from __future__ import annotations

import pytest
import torch

from slm.config import SLMConfig
from slm.model import SLM


def _tok(cfg: SLMConfig, device: str, batch: int = 1, length: int = 64) -> torch.Tensor:
    return torch.randint(1, 256, (batch, length), device=device)


def test_byte_gate_init_is_close_to_full_skip(make_cfg) -> None:
    cfg = make_cfg()
    model = SLM(cfg)
    gate = torch.sigmoid(model.byte_gate)
    assert gate.shape == (cfg.d_model,)
    assert torch.allclose(gate, torch.full_like(gate, 0.8808), atol=1e-3)


def test_byte_gate_gets_gradient(make_cfg, device) -> None:
    model = SLM(make_cfg()).to(device)
    model(_tok(model.cfg, device), loop_steps=2).float().sum().backward()
    assert model.byte_gate.grad is not None
    assert model.byte_gate.grad.abs().sum() > 0


def test_byte_gate_actually_scales_the_skip(make_cfg, device) -> None:
    model = SLM(make_cfg()).to(device).eval()
    tokens = _tok(model.cfg, device)
    with torch.no_grad():
        model.byte_gate.fill_(-20.0)  # gate -> 0：skip 关掉
        off = model(tokens, loop_steps=2).float()
        model.byte_gate.fill_(20.0)  # gate -> 1：全量 skip
        on = model(tokens, loop_steps=2).float()
    assert (off - on).abs().max() > 1e-3


@pytest.mark.parametrize("mix", ["mhc", "mean"])
def test_decode_flow_mix_runs(make_cfg, device, mix: str) -> None:
    cfg = make_cfg(decode_flow_mix=mix)
    model = SLM(cfg).to(device).eval()
    with torch.no_grad():
        logits = model(_tok(cfg, device), loop_steps=2)
    assert logits.shape == (1, 64, cfg.vocab_size)


def test_decode_flow_mix_changes_logits(make_cfg, device) -> None:
    """默认复用 mHC 的 H_pre；前提是各流已分化且 H_pre 非均匀（见 mhc.py 的初始化注释）。"""
    cfg = make_cfg(decode_flow_mix="mhc")
    model = SLM(cfg).to(device).eval()
    tokens = _tok(cfg, device)
    with torch.no_grad():
        model.loop.mhc.pre_raw.add_(torch.randn_like(model.loop.mhc.pre_raw))
        mhc = model(tokens, loop_steps=2)
        model.cfg.decode_flow_mix = "mean"
        mean = model(tokens, loop_steps=2)
    assert not torch.allclose(mhc, mean)


def test_decode_flow_mix_rejects_unknown() -> None:
    with pytest.raises(ValueError, match="decode_flow_mix"):
        SLM(SLMConfig(decode_flow_mix="bogus"))


@pytest.mark.parametrize("n_shared", [1, 3])
def test_shared_experts_scale_parameters(make_cfg, n_shared: int) -> None:
    cfg = make_cfg(n_shared=n_shared)
    with torch.device("meta"):
        model = SLM(cfg)
        base = SLM(make_cfg(n_shared=1))
    per_expert = 3 * cfg.d_model * cfg.m_exp  # gate + up + down
    delta = sum(p.numel() for p in model.parameters()) - sum(p.numel() for p in base.parameters())
    assert delta == (n_shared - 1) * per_expert


def test_loops_used_tracks_requested_steps(make_cfg, device) -> None:
    cfg = make_cfg(max_loop=4, attn_loop_group_boundaries=(2, 4), mhc_loop_group_boundaries=(2, 4))
    model = SLM(cfg).to(device).eval()
    with torch.no_grad():
        model(_tok(cfg, device, length=32), loop_steps=3)
    assert model.loop.loops_used == 3
