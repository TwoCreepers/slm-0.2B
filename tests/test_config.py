"""配置层：TOML 往返、未知字段/类型错误、关键字段默认值。"""

from __future__ import annotations

from pathlib import Path

import pytest

from slm.config import SLMConfig

REPO_CONFIG = Path(__file__).resolve().parent.parent / "config" / "config.toml"


def test_repo_config_toml_roundtrip() -> None:
    cfg = SLMConfig.load(REPO_CONFIG)
    text = cfg.to_toml()
    assert "decode_flow_mix" in text
    assert SLMConfig.from_toml(text) == cfg


def test_repo_config_file_covers_all_fields() -> None:
    """config.toml 的字段集合必须与 dataclass 一致，避免加了字段却忘了更新模板。"""
    cfg = SLMConfig.from_toml(REPO_CONFIG.read_text(encoding="utf-8"))
    assert set(cfg.to_dict()) == set(SLMConfig().to_dict())
    assert cfg.decode_flow_mix == "mhc"


def test_unknown_key_rejected() -> None:
    with pytest.raises(ValueError, match="未知配置项"):
        SLMConfig.from_dict({"nope": 1})


def test_type_mismatch_rejected() -> None:
    with pytest.raises(ValueError, match="类型不匹配"):
        SLMConfig.from_dict({"d_model": "big"})


def test_patch_size_matches_downsampling() -> None:
    cfg = SLMConfig()
    assert cfg.patch_size == cfg.down_factor**cfg.n_down == 16


@pytest.mark.parametrize("step,expected", [(0, 0), (1, 0), (2, 1), (4, 1), (5, 2), (15, 3)])
def test_loop_group_boundaries(step: int, expected: int) -> None:
    cfg = SLMConfig()
    assert cfg.loop_group_of(step, "attn") == expected
    assert cfg.loop_group_of(step, "mhc") == expected
