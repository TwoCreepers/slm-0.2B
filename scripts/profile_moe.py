"""MoE.forward 的算子级 CPU 开销（找出真正贵的那几段）。"""

from __future__ import annotations

import torch

from slm.config import SLMConfig
from slm.moe import MoE


def main() -> None:
    torch.manual_seed(0)
    cfg = SLMConfig.load("config/config.toml")
    dev = "cuda"
    moe = MoE(cfg).to(dev).eval()
    N = 128
    x = torch.randn(1, N, cfg.d_model, device=dev, dtype=torch.bfloat16)

    def fwd(flat=None):
        with torch.autocast(dev, dtype=torch.bfloat16):
            return moe(x)

    moe.set_prepared_weights(moe.expanded_weights(torch.bfloat16))
    for _ in range(5):
        fwd()
    torch.cuda.synchronize()

    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(10):
            fwd()
        torch.cuda.synchronize()

    print(f"=== MoE.forward x10, N={N} ===")
    rows = [e for e in prof.key_averages() if e.self_cpu_time_total > 0]
    rows.sort(key=lambda e: -e.self_cpu_time_total)
    tot = sum(e.self_cpu_time_total for e in rows)
    print(f"总 CPU {tot/1000/10:.2f} ms/次")
    for e in rows[:26]:
        print(f"  {e.self_cpu_time_total/1000/10:7.3f} ms  {100*e.self_cpu_time_total/tot:5.1f}%  x{e.count//10:<4d} {e.key[:46]}")

    # 拆路由 vs 专家 vs 共享专家
    flat = x.reshape(N, cfg.d_model)

    def timeit(fn, n=200):
        for _ in range(10):
            fn()
        torch.cuda.synchronize()
        import time

        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / n * 1e3

    print()
    with torch.autocast(dev, dtype=torch.bfloat16):
        t_route = timeit(lambda: moe._route(flat))
        out_r = moe._route(flat)
        weights = moe.expanded_weights(torch.bfloat16)
        t_exp = timeit(lambda: moe.expanded_weights(torch.bfloat16))
        from slm.moe import moe_experts

        max_n = int(out_r[4].max())
        t_experts = timeit(lambda: moe_experts(flat, weights, out_r[0], out_r[1], out_r[2], max_n, out_r[3]))
        sh_in = flat.float()
        t_shared = timeit(
            lambda: [sd(torch.nn.functional.silu(sg(sh_in)) * su(sh_in)) for sg, su, sd in zip(moe.shared_gates, moe.shared_ups, moe.shared_downs, strict=True)]
        )
    print(f"  _route        {t_route:7.3f} ms")
    print(f"  moe_experts   {t_experts:7.3f} ms")
    print(f"  shared expert {t_shared:7.3f} ms")
    print(f"  weights cast  {t_exp:7.3f} ms  (每轮一次，不在 16 步内)")


if __name__ == "__main__":
    main()
