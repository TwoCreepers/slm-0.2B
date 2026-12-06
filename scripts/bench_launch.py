"""区分 CPU launch 时间与 GPU 执行时间；对比 torch.compile 前后。"""

from __future__ import annotations

import argparse
import time

import torch

from slm.config import SLMConfig
from slm.model import SLM


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--tokens", type=int, nargs="+", default=[2048, 8192])
    args = ap.parse_args()

    torch.manual_seed(0)
    cfg = SLMConfig.load("config/config.toml")
    cfg.batch_size = 1
    cfg.use_checkpoint = False
    dev = "cuda"
    model = SLM(cfg).to(dev).eval()
    if args.compile:
        model.loop.compile_block()

    print(f"compile={args.compile}")
    print(f"{chr(39)}tokens{chr(39):>8} {chr(39)}launch ms{chr(39):>11} {chr(39)}total ms{chr(39):>10} {chr(39)}gpu ms{chr(39):>8} {chr(39)}cpu%/total{chr(39):>11}")
    for tok in args.tokens:
        ids = torch.randint(0, 256, (1, tok), device=dev)

        def fwd(ids=ids):
            with torch.autocast(dev, dtype=torch.bfloat16):
                return model(ids)

        for _ in range(4):
            fwd()
        torch.cuda.synchronize()

        n = 10
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        launch_tot, gpu_tot = 0.0, 0.0
        for _ in range(n):
            ev0.record()
            t0 = time.perf_counter()
            fwd()
            t_launch = time.perf_counter() - t0
            ev1.record()
            torch.cuda.synchronize()
            launch_tot += t_launch
            gpu_tot += ev0.elapsed_time(ev1)
        launch_ms = launch_tot / n * 1e3
        gpu_ms = gpu_tot / n
        tot_ms = max(launch_ms, gpu_ms)
        print(f"{tok:8d} {launch_ms:11.2f} {tot_ms:10.2f} {gpu_ms:8.2f} {100*launch_ms/tot_ms:10.0f}%")
        del ids
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
