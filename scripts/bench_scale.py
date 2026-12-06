"""规模扫描：区分 CPU launch-bound 与 GPU compute-bound。"""

from __future__ import annotations

import time

import torch

from slm.config import SLMConfig
from slm.model import SLM


def main() -> None:
    torch.manual_seed(0)
    cfg = SLMConfig.load("config/config.toml")
    cfg.batch_size = 1
    cfg.use_checkpoint = False
    dev = "cuda"
    model = SLM(cfg).to(dev).eval()

    print(f"{chr(39)}tokens{chr(39):>8} {chr(39)}patch{chr(39):>6} {chr(39)}wall ms{chr(39):>9} {chr(39)}ms/1k tok{chr(39):>10} {chr(39)}peak GB{chr(39):>8}")
    for tok in (1024, 2048, 4096, 8192, 16384):
        ids = torch.randint(0, 256, (1, tok), device=dev)

        def fwd(ids=ids):
            with torch.autocast(dev, dtype=torch.bfloat16):
                return model(ids)

        try:
            for _ in range(3):
                fwd()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            n = 10
            t0 = time.perf_counter()
            for _ in range(n):
                fwd()
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) / n * 1e3
        except torch.OutOfMemoryError:
            print(f"{tok:8d} OOM")
            torch.cuda.empty_cache()
            continue
        peak = torch.cuda.max_memory_allocated() / 1e9
        print(f"{tok:8d} {tok//16:6d} {ms:9.2f} {ms/tok*1000:10.3f} {peak:8.2f}")
        del ids
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
