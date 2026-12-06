"""交替 A/B 测量（抵消 GPU 状态漂移）：融合注意力开/关。"""

from __future__ import annotations

import time

import torch

import slm.attn_dispatch as disp
from slm.attn_dispatch import can_fuse as _can_fuse
from slm.config import SLMConfig
from slm.model import SLM

STEPS = 20
ROUNDS = 4


def block_ms(fn) -> float:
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

    def fwd_only():
        with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16):
            return model(ids)

    def fwd_bwd():
        with torch.autocast(dev, dtype=torch.bfloat16):
            logits = model(ids)
            loss = torch.nn.functional.cross_entropy(
                logits[:, :-1].reshape(-1, cfg.vocab_size).float(),
                ids[:, 1:].reshape(-1),
            )
        loss.backward()

    def ab(fn, name):
        best = {"off": float("inf"), "on": float("inf")}
        for _ in range(ROUNDS):
            for tag in ("off", "on"):
                disp.can_fuse = (lambda q: False) if tag == "off" else _can_fuse
                for _ in range(2):
                    fn()
                best[tag] = min(best[tag], block_ms(fn))
        o, n = best["off"], best["on"]
        print(f"{name:10s}: 原 {o:7.1f} ms   融合 {n:7.1f} ms   {o/n:.3f}x   省 {o-n:6.1f} ms")
        return o, n

    f_off, f_on = ab(fwd_only, "forward")
    fb_off, fb_on = ab(fwd_bwd, "fwd+bwd")
    print(f"{chr(39)}backward{chr(39):10s}: 原 {fb_off-f_off:7.1f} ms   融合 {fb_on-f_on:7.1f} ms   {(fb_off-f_off)/(fb_on-f_on):.3f}x   省 {(fb_off-f_off)-(fb_on-f_on):6.1f} ms")


if __name__ == "__main__":
    main()
