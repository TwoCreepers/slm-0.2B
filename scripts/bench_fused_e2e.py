"""集成后的端到端对比：融合注意力开/关的整模型耗时。"""

from __future__ import annotations

import time

import torch

import slm.attn_dispatch as disp
from slm.attn_dispatch import can_fuse as _can_fuse
from slm.config import SLMConfig
from slm.model import SLM
from slm.train import build_optimizers


def bench(fn, warmup: int = 3, rep: int = 8) -> float:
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
    cfg = SLMConfig.load("config/config.toml")
    cfg.batch_size = 1
    cfg.use_checkpoint = False
    cfg.compile = False
    dev = "cuda"
    model = SLM(cfg).to(dev).eval()
    ids = torch.randint(0, 256, (1, 2048), device=dev)

    def fwd():
        with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16):
            return model(ids)

    disp.can_fuse = lambda q: False
    t_off = bench(fwd)
    disp.can_fuse = _can_fuse
    t_on = bench(fwd)
    print(f"forward  tokens=2048:  原实现 {t_off:7.1f} ms   融合 {t_on:7.1f} ms   {t_off/t_on:.2f}x  (省 {t_off-t_on:.1f} ms)")

    # 训练步（fwd+bwd+optim）
    model.train()
    opts = build_optimizers(model, cfg)

    def step():
        with torch.autocast(dev, dtype=torch.bfloat16):
            logits = model(ids)
            loss = torch.nn.functional.cross_entropy(
                logits[:, :-1].reshape(-1, cfg.vocab_size).float(),
                ids[:, 1:].reshape(-1),
            )
        loss.backward()
        for o in opts:
            o.step()
        for o in opts:
            o.zero_grad(set_to_none=True)

    disp.can_fuse = lambda q: False
    t_off2 = bench(step, warmup=2, rep=6)
    disp.can_fuse = _can_fuse
    t_on2 = bench(step, warmup=2, rep=6)
    print(f"train step tokens=2048: 原实现 {t_off2:7.1f} ms   融合 {t_on2:7.1f} ms   {t_off2/t_on2:.2f}x  (省 {t_off2-t_on2:.1f} ms)")


if __name__ == "__main__":
    main()
