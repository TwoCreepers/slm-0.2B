"""验证分块滑窗注意力与稠密实现的数值等价性。"""
import torch

from slm.attention import causal_mask, silu_attn, silu_attn_window

torch.manual_seed(0)
for (B, H, L, D, w) in [(2, 4, 1000, 16, 8), (2, 3, 64, 8, 8), (1, 4, 3000, 16, 8), (1, 2, 129, 4, 4)]:
    q = torch.randn(B, H, L, D)
    k = torch.randn(B, H, L, D)
    v = torch.randn(B, H, L, D)
    a = torch.randn(H)
    ref = silu_attn(q, k, v, a, causal_mask(L, L, w))
    for chunk in (256, 1024):
        got = silu_attn_window(q, k, v, a, w, chunk=chunk)
        diff = (ref - got).abs().max().item()
        print(f"B={B} H={H} L={L} w={w} chunk={chunk}: max|diff|={diff:.3e}", "OK" if diff < 1e-5 else "FAIL")

# 反传一致性
q1 = torch.randn(1, 4, 512, 16, requires_grad=True)
k1 = torch.randn(1, 4, 512, 16, requires_grad=True)
v1 = torch.randn(1, 4, 512, 16, requires_grad=True)
a1 = torch.randn(4, requires_grad=True)
q2, k2, v2, a2 = (t.detach().clone().requires_grad_() for t in (q1, k1, v1, a1))
r1 = silu_attn(q1, k1, v1, a1, causal_mask(512, 512, 8)).sum()
r1.backward()
r2 = silu_attn_window(q2, k2, v2, a2, 8).sum()
r2.backward()
for name, t1, t2 in [("q", q1, q2), ("k", k1, k2), ("v", v1, v2), ("a", a1, a2)]:
    assert t1.grad is not None and t2.grad is not None
    d = (t1.grad - t2.grad).abs().max().item()
    print(f"grad {name}: max|diff|={d:.3e}", "OK" if d < 1e-5 else "FAIL")
