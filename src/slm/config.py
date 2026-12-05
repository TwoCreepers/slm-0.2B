"""SLMConfig：模型 + 训练超参，支持 dict/json/toml 序列化（断点续炼时随 ckpt 存副本）。"""

from __future__ import annotations

import dataclasses
import json
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, get_args, get_origin, get_type_hints

# 字段 -> (分组标题, 行内注释)，用于生成带注释的 TOML（to_toml）。
_FIELD_META: dict[str, tuple[str, str]] = {
    "vocab_size": ("词表 / 数据", "256 字节 + BOS/EOS/PAD，共 259"),
    "max_len": ("词表 / 数据", "byte 长度，需为 16 的倍数（patch 对齐）"),
    "d_model": ("维度", "隐藏维度"),
    "rope_dim": ("维度", "只旋转前 rope_dim 维（其余直通）"),
    "rope_base": ("维度", "前端/后端 RoPE base（byte 分辨率）"),
    "rope_base_main": ("维度", "主层 RoPE base（patch 分辨率），建议 /16 起步扫"),
    "swa_window": ("滑窗", "因果滑窗：self + 前 swa_window-1 个 token，可跨 patch"),
    "down_factor": ("下/上采样", "每次下采样倍数"),
    "n_down": ("下/上采样", "下采样次数，patch = down_factor ** n_down 个 byte"),
    "n_heads": ("主层 Loop", "主层注意力头数"),
    "n_kv_heads": ("主层 Loop", "KV 头数，q:k = n_heads:n_kv_heads（GQA）"),
    "max_loop": ("主层 Loop", "最大循环步数"),
    "min_loop": ("主层 Loop", "最小循环步数（推理早退下限）"),
    "mhc_n": ("主层 Loop", "mHC 并行残差流数"),
    "attn_loop_group_boundaries": ("主层 Loop", "注意力投影循环分组边界（左闭右开）"),
    "mhc_loop_group_boundaries": ("主层 Loop", "mHC 映射循环分组边界（左闭右开）"),
    "n_experts": ("MoE", "专家数"),
    "n_shared": ("MoE", "共享专家数"),
    "m_exp": ("MoE", "专家中间维（0.2B 目标）"),
    "moe_topk": ("MoE", "每 token 激活的专家数"),
    "moe_gate": ("MoE", "门控函数名"),
    "tie_embedding": ("输出", "输出头与 embedding 共享权重"),
    "data_dir": ("训练", "tokenized 数据目录"),
    "batch_size": ("训练", "每步样本数"),
    "grad_accum_steps": ("训练", "梯度累积步数"),
    "seed": ("训练", "随机种子"),
    "max_grad_norm": ("训练", "梯度裁剪阈值"),
    "use_checkpoint": ("训练", "Loop 每步激活重算（省显存）"),
    "exit_lambda": ("训练", "早退正则权重"),
    "log_every": ("训练", "TensorBoard 刷日志步数"),
    "probe_every": ("训练", "每隔多少步打印一次平均 loop 次数（<=0 关闭）"),
    "lr": ("训练", "峰值学习率"),
    "weight_decay": ("训练", "权重衰减"),
    "warmup_steps": ("训练", "warmup 步数"),
    "warmup_start_ratio": ("训练", "warmup 起始学习率系数（相对峰值，非 0 起涨）"),
    "max_steps": ("训练", "总训练步数"),
    "min_lr": ("训练", "余弦退火终点学习率"),
    "amp_dtype": ("训练", "混合精度类型（bf16，无需 grad scaler）"),
    "ckpt_dir": ("训练", "检查点目录"),
    "keep_last_k": ("训练", "滚动检查点：只保留最近 k 个"),
    "save_every": ("训练", "每多少步保存一次检查点（<=0 表示只在结束/中断时保存）"),
    "save_config_copy": ("训练", "ckpt 同目录存 config 副本"),
}


@dataclass
class SLMConfig:
    # ---- 词表 / 数据 ----
    vocab_size: int = 259  # 256 字节 + BOS/EOS/PAD
    max_len: int = 8192  # byte，=16 的倍数（patch 对齐）
    # ---- 维度 ----
    d_model: int = 640
    rope_dim: int = 64
    rope_base: float = 10000.0  # 前端/后端（byte 分辨率）
    rope_base_main: float = 10000.0  # 主层（patch 分辨率），建议 /16 起步扫
    # ---- 滑窗 ----
    swa_window: int = 8  # 因果，self+前7，可跨 patch
    # ---- 下/上采样 ----
    down_factor: int = 4
    n_down: int = 2  # patch = 16 byte
    # ---- 主层 Loop ----
    n_heads: int = 4
    n_kv_heads: int = 2  # q:k = 2:1 GQA
    max_loop: int = 16
    min_loop: int = 1
    mhc_n: int = 2  # mHC 并行残差流数
    attn_loop_group_boundaries: tuple[int, ...] = (2, 5, 10, 16)
    mhc_loop_group_boundaries: tuple[int, ...] = (2, 5, 10, 16)
    # ---- MoE ----
    n_experts: int = 128
    n_shared: int = 1
    m_exp: int = 768  # 0.2B 目标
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
    use_checkpoint: bool = True  # Loop 每步激活重算（省显存）
    exit_lambda: float = 1e-3
    log_every: int = 50  # TensorBoard 刷日志步数
    probe_every: int = 50  # 每隔多少步打印平均 loop 次数（<=0 关闭）
    lr: float = 3e-4
    weight_decay: float = 0.1
    warmup_steps: int = 1000
    warmup_start_ratio: float = 0.1  # warmup 起始 lr 系数（相对峰值）
    max_steps: int = 100000
    min_lr: float = 1e-7
    amp_dtype: str = "bfloat16"  # bf16，无需 grad scaler
    ckpt_dir: str = "checkpoints"
    keep_last_k: int = 3  # 滚动检查点，只留最近 k 个
    save_every: int = 1000  # 每多少步存一次 ckpt（<=0 关闭周期保存）
    save_config_copy: bool = True  # ckpt 同目录存 config 副本

    @property
    def patch_size(self) -> int:
        return self.down_factor**self.n_down

    def loop_group_of(self, step: int, which: str = "attn") -> int:
        """循环步 step（0-based）属于哪个解耦分组。"""
        b = self.attn_loop_group_boundaries if which == "attn" else self.mhc_loop_group_boundaries
        for g, end in enumerate(b):
            if step < end:
                return g
        return len(b) - 1

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["attn_loop_group_boundaries"] = list(self.attn_loop_group_boundaries)
        d["mhc_loop_group_boundaries"] = list(self.mhc_loop_group_boundaries)
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> SLMConfig:
        """从 dict 构造；缺省字段取默认值，未知字段报错。支持一层 TOML 表（如 [train]）。"""
        hints = get_type_hints(cls)
        known = {f.name for f in dataclasses.fields(cls)}
        values: dict[str, Any] = {}
        unknown: list[str] = []

        def merge(mapping: Mapping[str, Any]) -> None:
            for key, value in mapping.items():
                if isinstance(value, dict) and key not in known:
                    merge(value)
                elif key in known:
                    if key in values:
                        raise ValueError(f"配置项 {key} 重复定义")
                    values[key] = _coerce(key, value, hints[key])
                else:
                    unknown.append(key)

        merge(d)
        if unknown:
            raise ValueError(f"未知配置项: {', '.join(sorted(unknown))}")
        return cls(**values)

    def to_toml(self) -> str:
        """序列化成带注释的 TOML 文本。"""
        lines = [
            "# SLM 配置（TOML）。字段与 src/slm/config.py 的 SLMConfig 一一对应。",
            "# 以默认值为模板生成：布尔写 true/false，数组写 [1, 2, 3]；未知字段会报错。",
            "",
        ]
        section = ""
        for field in dataclasses.fields(self):
            title, comment = _FIELD_META.get(field.name, ("", ""))
            if title and title != section:
                if section:
                    lines.append("")
                lines.append(f"# ---------------- {title} ----------------")
                section = title
            line = f"{field.name} = {_toml_literal(getattr(self, field.name))}"
            lines.append(f"{line}  # {comment}" if comment else line)
        return "\n".join(lines) + "\n"

    @classmethod
    def from_toml(cls, text: str) -> SLMConfig:
        return cls.from_dict(tomllib.loads(text))

    def save(self, path: str | Path) -> None:
        """按后缀决定格式：.toml 写 TOML，其余写 JSON。"""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.suffix.lower() == ".toml":
            p.write_text(self.to_toml(), encoding="utf-8")
        else:
            p.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> SLMConfig:
        """按后缀读取：.toml 走 TOML，其余走 JSON（兼容旧 checkpoint 的 config 副本）。"""
        p = Path(path)
        if p.suffix.lower() == ".toml":
            return cls.from_toml(p.read_text(encoding="utf-8"))
        return cls.from_dict(json.loads(p.read_text(encoding="utf-8")))


def _toml_literal(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return _toml_float(value)
    if isinstance(value, str):
        return _toml_string(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_literal(v) for v in value) + "]"
    raise TypeError(f"无法写入 TOML 的类型: {type(value).__name__}")


def _toml_float(value: float) -> str:
    """浮点写 TOML：小数量级用 e 表示法（3e-4 而不是 0.0003），确保解析回 float。"""
    if value != value:
        return "nan"
    if value == float("inf"):
        return "inf"
    if value == float("-inf"):
        return "-inf"
    if value == 0:
        return "0.0"
    text = repr(value)
    if "e" in text or "E" in text:
        mantissa, exponent = text.lower().split("e")
        return f"{mantissa}e{int(exponent)}"
    sign = "-" if text.startswith("-") else ""
    body = text.lstrip("-")
    if abs(value) < 1e-2 and "." in body:
        integer, fraction = body.split(".")
        fraction = fraction.rstrip("0")
        if integer == "0":
            zeros = len(fraction) - len(fraction.lstrip("0"))
            digits = fraction.lstrip("0")
            exponent = -(zeros + 1)
        else:
            digits = (integer + fraction).lstrip("0")
            exponent = len(integer) - 1
        return f"{sign}{digits}e{exponent}"
    return sign + body


def _toml_string(s: str) -> str:
    out = ['"']
    for ch in s:
        if ch == '"':
            out.append('\\"')
        elif ch == "\\":
            out.append("\\\\")
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif ord(ch) < 0x20 or ord(ch) == 0x7F:
            out.append(f"\\u{ord(ch):04X}")
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def _coerce(name: str, value: Any, hint: Any) -> Any:
    """按 dataclass 字段类型校验/转换 TOML 值（TOML 数组 -> tuple 等）。"""
    origin = get_origin(hint)
    if hint is bool:
        if isinstance(value, bool):
            return value
    elif hint is int:
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    elif hint is float:
        if isinstance(value, int | float) and not isinstance(value, bool):
            return float(value)
    elif hint is str:
        if isinstance(value, str):
            return value
    elif origin is tuple:
        args = get_args(hint)
        if args and args[0] is int:
            if isinstance(value, (list, tuple)) and all(isinstance(v, int) and not isinstance(v, bool) for v in value):
                return tuple(value)
    else:
        return value
    raise ValueError(f"配置项 {name} 类型不匹配：期望 {hint}，实际 {value!r}")
