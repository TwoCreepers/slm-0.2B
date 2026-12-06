"""容量路由的实际丢弃率与 cap 余量。"""

from __future__ import annotations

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
    moe = model.loop.moe
    print(f"capacity_factor={moe.capacity_factor}  cap={moe.cap}  (patch 上限 {cfg.max_len // 16})")

    for tok in (2048, 4096, 8192):
        ids = torch.randint(0, 256, (1, tok), device=dev)
        moe.reset_dropped()
        with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16):
            model(ids)
        n = tok // 16 * cfg.moe_topk
        print(f"  tokens={tok:5d} patch={tok//16:4d}  pairs={n:6d}  dropped={moe.dropped_rate*100:6.3f}%")
        del ids
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
