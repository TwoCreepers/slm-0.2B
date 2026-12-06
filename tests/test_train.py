"""优化器分组：路由/尺度/偏置类参数不吃 weight decay，且每个可训练参数只被一个优化器接管。"""

from __future__ import annotations

import pytest

from slm.model import SLM
from slm.train import build_optimizers

NO_DECAY = ("loop.mhc.", "loop.step_emb", "loop.exit_emb", "loop.exit_head", "byte_gate")
DECAYED = ("loop.moe.w_gate", "loop.moe.w_down", "loop.attn.wq.0", "loop.moe.shared_gates.0", "embed")


def _weight_decay_by_param(muon, adamw) -> dict[int, float]:
    wd: dict[int, float] = {}
    for opt in (muon, adamw):
        for group in opt.param_groups:
            for p in group["params"]:
                assert id(p) not in wd, "同一个参数出现在多个组里"
                wd[id(p)] = float(group["weight_decay"])
    return wd


def test_every_trainable_param_is_optimized(make_cfg) -> None:
    cfg = make_cfg()
    model = SLM(cfg)
    muon, adamw = build_optimizers(model, cfg)
    wd = _weight_decay_by_param(muon, adamw)
    assert set(wd) == {id(p) for p in model.parameters() if p.requires_grad}


def test_routing_and_bias_params_are_not_decayed(make_cfg) -> None:
    cfg = make_cfg()
    model = SLM(cfg)
    muon, adamw = build_optimizers(model, cfg)
    wd = _weight_decay_by_param(muon, adamw)
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith(NO_DECAY) or p.dim() < 2:
            assert wd[id(p)] == 0.0, f"{name} 不该衰减"
        elif name.startswith(DECAYED):
            assert wd[id(p)] == pytest.approx(cfg.weight_decay), f"{name} 应该衰减"


def test_mhc_params_are_not_decayed(make_cfg) -> None:
    """mHC 的 H_pre/H_post/H_res 被 wd 压向均匀等于杀掉各流多样性（实测 flow_diff 0.50->0.064）。"""
    cfg = make_cfg()
    model = SLM(cfg)
    muon, adamw = build_optimizers(model, cfg)
    wd = _weight_decay_by_param(muon, adamw)
    for name in ("pre_raw", "post", "res_raw"):
        assert wd[id(getattr(model.loop.mhc, name))] == 0.0, name


def test_attention_scales_and_norm_gains_are_not_decayed(make_cfg) -> None:
    """a_h / s_h / norm gain 也是尺度参数：被 wd 拉向 0 会直接改掉每层的有效增益。"""
    cfg = make_cfg()
    model = SLM(cfg)
    muon, adamw = build_optimizers(model, cfg)
    wd = _weight_decay_by_param(muon, adamw)
    checked = 0
    for name, p in model.named_parameters():
        if name.endswith(("qk.a_h", "qk.s_h", "norm.weight")):
            assert wd[id(p)] == 0.0, f"{name} 不该衰减"
            checked += 1
    assert checked >= 10  # front/back swa、downs/ups、主层、moe_norm、final_norm 都覆盖到
