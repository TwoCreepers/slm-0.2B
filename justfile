# 本仓库在 Windows 下开发，系统没有 sh，统一用 pwsh 执行配方。
set windows-shell := ["pwsh", "-NoProfile", "-Command"]
set shell := ["pwsh", "-NoProfile", "-Command"]

# 默认打印 --list。
default: 
    @just --list

# 用 config/config.toml 训练
train:
    $Env:TRITON_DEFAULT_FP_FUSION = "1"; uv run slm-train --config config/config.toml --compile