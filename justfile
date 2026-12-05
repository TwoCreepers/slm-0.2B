# 本仓库在 Windows 下开发，系统没有 sh，统一用 pwsh 执行配方。
set windows-shell := ["pwsh", "-NoProfile", "-Command"]
set shell := ["pwsh", "-NoProfile", "-Command"]

# 默认打印 --list。
default: 
    @just --list

# 用 config/config.toml 训练
train:
    $Env:TRITON_DEFAULT_FP_FUSION = "1"; uv run slm-train --config config/config.toml --compile

# 用 config/config.toml 校准 exit 头（自动取最新 ckpt）
calibrate:
    $Env:TRITON_DEFAULT_FP_FUSION = "1"; uv run slm-calibrate --config config/config.toml

# 用 config/config.toml 训练 + 校准一条龙
pipeline:
    $Env:TRITON_DEFAULT_FP_FUSION = "1"; uv run slm-pipeline --config config/config.toml

# 按 config 的 max_len/align 重新预处理语料
data input="MiniYuanYuan/corpus/raw":
    uv run slm-data --config config/config.toml --input {{input}}
