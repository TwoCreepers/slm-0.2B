"""融合 kernel 前向+反向的速度对比（含 autograd）。"""

from __future__ import annotations

import time

import torch

from slm.attention import causal_mask, silu_attn, silu_attn_window
from slm.attn_triton import silu_attn_fused


def bench(fn, warmup: int = 10, rep: int = 40) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(rep):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
    ts.sort()
    return ts[len(ts) // 2]


def main() -> None:
    torch.manual_seed(0)
    dev = "cuda"
    dt = torch.bfloat16

    print(f"{chr(39)}case{chr(39):<18} {chr(39)}torch fwd+bwd{chr(39):>14} {chr(39)}triton{chr(39):>10} {chr(39)}x{chr(39):>6}")
    for L, w in ((128, None), (512, None), (2048, 8), (8192, 8)):
        q0 = torch.randn(1, 4, L, 160, device=dev, dtype=dt)
        k0 = torch.randn(1, 4, L, 160, device=dev, dtype=dt)
        v0 = torch.randn(1, 4, L, 160, device=dev, dtype=dt)
        do = torch.randn_like(q0)
        m = causal_mask(L, L, device=dev) if w is None else None

        def ref():
            q, k, v = q0.clone().requires_grad_(), k0.clone().requires_grad_(), v0.clone().requires_grad_()
            out = silu_attn(q, k, v, m) if w is None else silu_attn_window(q, k, v, w)
            (out.float() * do.float()).sum().backward()

        def new():
            q, k, v = q0.clone().requires_grad_(), k0.clone().requires_grad_(), v0.clone().requires_grad_()
            out = silu_attn_fused(q, k, v, w)
            (out.float() * do.float()).sum().backward()

        t_ref = bench(ref)
        t_new = bench(new)
        tag = f"L={L} w={w or chr(39)+chr(39)}"
        print(f"{tag:<18} {t_ref*1000:12.1f} us {t_new*1000:8.1f} us {t_ref/t_new:5.2f}x")


if __name__ == "__main__":
    main()
