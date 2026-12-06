"""端到端 A/B：融合注意力开/关，长时间平均（30 步 x 2 轮交替）。"""

from __future__ import annotations

import time

import torch

import slm.attn_dispatch as disp
from slm.attn_dispatch import can_fuse as _can_fuse
from slm.config import SLMConfig
from slm.model import SLM
from slm.train import build_optimizers

STEPS = 30


def run_block(fn) -> float:
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(STEPS):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / STEPS * 1e3


def main() -> None:
    torch.manual_seed(0)
    cfg = SLMConfig.load("config/config.toml")
    cfg.batch_size = 1
    cfg.use_checkpoint = False
    cfg.compile = False
    dev = "cuda"
    model = SLM(cfg).to(dev)
    ids = torch.randint(0, 256, (1, 2048), device=dev)
    opts = build_optimizers(model, cfg)

    def fwd():
        with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16):
            return model(ids)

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

    res = {"off": [], "on": []}
    for _ in range(2):
        disp.can_fuse = lambda q: False
        res["off"].append(run_block(fwd))
        disp.can_fuse = _can_fuse
        res["on"].append(run_block(fwd))
    f_off, f_on = min(res["off"]), min(res["on"])
    print(f"forward   : 原实现 {f_off:7.1f} ms   融合 {f_on:7.1f} ms   {f_off/f_on:.2f}x  (省 {f_off-f_on:.1f} ms)")

    res = {"off": [], "on": []}
    for _ in range(2):
        disp.can_fuse = lambda q: False
        res["off"].append(run_block(step))
        disp.can_fuse = _can_fuse
        res["on"].append(run_block(step))
    s_off, s_on = min(res["off"]), min(res["on"])
    print(f"train step: 原实现 {s_off:7.1f} ms   融合 {s_on:7.1f} ms   {s_off/s_on:.2f}x  (省 {s_off-s_on:.1f} ms)")


if __name__ == "__main__":
    main()
