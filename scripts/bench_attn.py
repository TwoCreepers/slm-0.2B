"""注意力各变体耗时基准：稠密 mask 的 einsum vs 稀疏等价实现。"""

from __future__ import annotations

import time

import torch
import torch.nn.functional as F

from slm.attention import (
    causal_mask,
    group_mask,
    group_mask_expand,
    silu_attn,
    silu_attn_window,
)
from slm.config import SLMConfig


def bench(fn, warmup: int = 5, rep: int = 20) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(rep):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
    ts.sort()
    return ts[len(ts) // 2]


# ---------- 稀疏等价实现（不需要写 kernel，只换运算形状） ----------


def attn_grouped(q, k, v, f: int):
    """下采样：每行 f 个 key，q:(B,H,G,D) k/v:(B,H,G*f,D)。"""
    B, H, G, D = q.shape
    kc = k.view(B, H, G, f, D)
    vc = v.view(B, H, G, f, D)
    s = (q.unsqueeze(3) * kc).sum(-1)  # (B,H,G,f)
    s = F.silu(s) * (1.0 / f)
    return (s.unsqueeze(-1) * vc).sum(3)


def attn_expand(q, k, v, f: int):
    """上采样：每行 1 个 key，q:(B,H,G*f,D) k/v:(B,H,G,D)。"""
    kc = k.repeat_interleave(f, dim=2)
    vc = v.repeat_interleave(f, dim=2)
    s = (q * kc).sum(-1, keepdim=True)
    return F.silu(s) * vc


def attn_window_shift(q, k, v, window: int):
    """滑窗：逐 offset 移位累加，不构造 (L,window) 大矩阵。"""
    B, H, L, D = q.shape
    out = torch.zeros_like(q)
    for j in range(window):
        shift = window - 1 - j  # key = i - shift
        kj = F.pad(k, (0, 0, shift, 0))[:, :, :L] if shift else k
        vj = F.pad(v, (0, 0, shift, 0))[:, :, :L] if shift else v
        out = out + F.silu((q * kj).sum(-1, keepdim=True)) * vj
    n = torch.arange(1, L + 1, device=q.device).clamp(max=window).to(q.dtype)
    return out / n.view(1, 1, L, 1)


def main() -> None:
    torch.manual_seed(0)
    cfg = SLMConfig.load("config/config.toml")
    dev = "cuda"
    B, L = 1, cfg.max_len
    f, d = cfg.down_factor, cfg.d_model
    L1, L2 = L // f, L // (f * f)
    H, Dk = cfg.n_heads, d // cfg.n_heads
    nk = cfg.n_kv_heads
    print(f"B={B} L={L} d={d} heads={H} kv={nk} head_dim={Dk} f={f} window={cfg.swa_window}")
    print(f"patch L2={L2}")

    def rnd(*shape):
        return torch.randn(*shape, device=dev, dtype=torch.bfloat16)

    rows = []

    def run(name: str, fn_dense, fn_sparse, n: int):
        td = bench(fn_dense)
        ts = bench(fn_sparse) if fn_sparse is not None else float("nan")
        speed = td / ts if ts and ts == ts else float("nan")
        rows.append((name, td, ts, speed, n))
        print(f"  {name:34s} dense {td:7.2f} ms   sparse {ts:7.2f} ms   x{speed:6.2f}")

    # 下采样 8192 -> 2048
    q, k, v = rnd(B, H, L1, Dk), rnd(B, H, L, Dk), rnd(B, H, L, Dk)
    m = group_mask(L1, L, f, device=dev)
    run("downs 0 (8192->2048)", lambda: silu_attn(q, k, v, m), lambda: attn_grouped(q, k, v, f), 1)
    # 下采样 2048 -> 512
    q2, k2, v2 = rnd(B, H, L2, Dk), rnd(B, H, L1, Dk), rnd(B, H, L1, Dk)
    m2 = group_mask(L2, L1, f, device=dev)
    run("downs 1 (2048->512)", lambda: silu_attn(q2, k2, v2, m2), lambda: attn_grouped(q2, k2, v2, f), 1)
    # 上采样 512 -> 2048
    q3, k3, v3 = rnd(B, H, L1, Dk), rnd(B, H, L2, Dk), rnd(B, H, L2, Dk)
    m3 = group_mask_expand(L1, L2, f, device=dev)
    run("ups 0 (512->2048)", lambda: silu_attn(q3, k3, v3, m3), lambda: attn_expand(q3, k3, v3, f), 1)
    # 上采样 2048 -> 8192
    q4, k4, v4 = rnd(B, H, L, Dk), rnd(B, H, L1, Dk), rnd(B, H, L1, Dk)
    m4 = group_mask_expand(L, L1, f, device=dev)
    run("ups 1 (2048->8192)", lambda: silu_attn(q4, k4, v4, m4), lambda: attn_expand(q4, k4, v4, f), 1)
    # 前端滑窗 8192, window=8
    q5, k5, v5 = rnd(B, H, L, Dk), rnd(B, H, L, Dk), rnd(B, H, L, Dk)
    w = cfg.swa_window
    run("front_swa (8192 w=8)", lambda: silu_attn_window(q5, k5, v5, w), lambda: attn_window_shift(q5, k5, v5, w), 2)
    # 主层稠密 512
    q6, k6, v6 = rnd(B, H, L2, Dk), rnd(B, H, L2, Dk), rnd(B, H, L2, Dk)
    mm = causal_mask(L2, L2, device=dev)
    run("main dense (512, x16 steps)", lambda: silu_attn(q6, k6, v6, mm), lambda: silu_attn(q6, k6, v6, mm), 16)

    print()
    tot_d = sum(t * n for _, t, _, _, n in rows)
    tot_s = sum((s if s == s else 0.0) * n for _, _, s, _, n in rows)
    print(f"attention 合计 forward: dense {tot_d:.2f} ms  ->  sparse {tot_s:.2f} ms")

    # 数值一致性
    print()
    d1 = (attn_grouped(q, k, v, f) - silu_attn(q, k, v, m)).abs().max().item()
    d2 = (attn_expand(q4, k4, v4, f) - silu_attn(q4, k4, v4, m4)).abs().max().item()
    d3 = (attn_window_shift(q5, k5, v5, w) - silu_attn_window(q5, k5, v5, w)).abs().max().item()
    print(f"max|sparse - dense|: down {d1:.3e}  up {d2:.3e}  window {d3:.3e}")


if __name__ == "__main__":
    main()
