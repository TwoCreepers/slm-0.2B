"""融合 kernel 的前向/反向数值校验（fp32 与 bf16）。"""

from __future__ import annotations

import torch

from slm.attention import causal_mask, silu_attn, silu_attn_window
from slm.attn_triton import silu_attn_fused


def check(dt, L, window, B=2, H=4):
    dev = "cuda"
    torch.manual_seed(0)

    def mk():
        return torch.randn(B, H, L, 160, device=dev, dtype=dt)

    q0, k0, v0 = mk(), mk(), mk()
    do = mk()

    q1 = q0.clone().requires_grad_()
    k1 = k0.clone().requires_grad_()
    v1 = v0.clone().requires_grad_()
    if window is None:
        ref = silu_attn(q1, k1, v1, causal_mask(L, L, device=dev))
    else:
        ref = silu_attn_window(q1, k1, v1, window)
    (ref.float() * do.float()).sum().backward()

    q2 = q0.clone().requires_grad_()
    k2 = k0.clone().requires_grad_()
    v2 = v0.clone().requires_grad_()
    got = silu_attn_fused(q2, k2, v2, window)
    (got.float() * do.float()).sum().backward()

    scale = ref.float().abs().max().item()
    d_out = (got.float() - ref.float()).abs().max().item() / scale
    for name, a, b in (
        ("dq", q1.grad, q2.grad),
        ("dk", k1.grad, k2.grad),
        ("dv", v1.grad, v2.grad),
    ):
        assert a is not None and b is not None
        rel = (a.float() - b.float()).abs().max().item() / a.float().abs().max().clamp(min=1e-9).item()
        print(f"    {name} rel {rel:.2e}", end="")
    print(f"   out rel {d_out:.2e}")


def main() -> None:
    print("=== fp32 ===")
    for L in (128, 512):
        print(f"  dense L={L}")
        check(torch.float32, L, None)
    for L in (512, 2048):
        print(f"  w=8 L={L}")
        check(torch.float32, L, 8)

    print("=== bf16 ===")
    for L in (128, 512):
        print(f"  dense L={L}")
        check(torch.bfloat16, L, None)
    for L in (512, 2048):
        print(f"  w=8 L={L}")
        check(torch.bfloat16, L, 8)


if __name__ == "__main__":
    main()
