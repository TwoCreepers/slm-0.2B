"""融合之后再做一次 no-op 分解：剩余 CPU 开销在哪。"""

from __future__ import annotations

import time

import torch

from slm.config import SLMConfig
from slm.model import SLM


def launch_ms(model, ids, n: int = 8) -> float:
    def fwd(ids=ids):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            return model(ids)

    for _ in range(3):
        fwd()
    torch.cuda.synchronize()
    tot = 0.0
    for _ in range(n):
        t0 = time.perf_counter()
        fwd()
        tot += time.perf_counter() - t0
    torch.cuda.synchronize()
    return tot / n * 1e3


def _down(f):
    return lambda x, _f=f: torch.zeros(x.shape[0], x.shape[1] // _f, x.shape[2], device=x.device, dtype=x.dtype)


def _up(f):
    return lambda x, _f=f: torch.zeros(x.shape[0], x.shape[1] * _f, x.shape[2], device=x.device, dtype=x.dtype)


def main() -> None:
    torch.manual_seed(0)
    cfg = SLMConfig.load("config/config.toml")
    cfg.batch_size = 1
    cfg.use_checkpoint = False
    dev = "cuda"
    ids = torch.randint(0, 256, (1, 2048), device=dev)
    f = cfg.down_factor

    def fresh():
        return SLM(cfg).to(dev).eval()

    base = launch_ms(fresh(), ids)
    print(f"baseline                     {base:8.2f} ms")

    cases = [
        ("no-op loop.moe", lambda m: setattr(m.loop.moe, "forward", lambda x: torch.zeros_like(x))),
        ("no-op loop.attn", lambda m: setattr(m.loop.attn, "forward", lambda x, g, rope=None, positions=None: torch.zeros_like(x))),
        ("no-op loop.mhc", lambda m: setattr(m.loop, "mhc", type("Z", (), {"pre_mix": staticmethod(lambda f_, g: f_[:, :, 0]), "step": staticmethod(lambda fx, z, g: fx + z.unsqueeze(2))})())),
        ("no-op front_swa", lambda m: setattr(m.front_swa, "forward", lambda x, rope=None, positions=None: torch.zeros_like(x))),
        ("no-op back_swa", lambda m: setattr(m.back_swa, "forward", lambda x, rope=None, positions=None: torch.zeros_like(x))),
        ("no-op downs", lambda m: [setattr(m.downs[i], "forward", _down(f)) for i in range(2)]),
        ("no-op ups", lambda m: [setattr(m.ups[i], "forward", _up(f)) for i in range(2)]),
    ]
    for name, patch in cases:
        m = fresh()
        try:
            patch(m)
            t = launch_ms(m, ids)
            print(f"{name:28s} {t:8.2f} ms   saves {base - t:7.2f} ms ({100*(base-t)/base:4.1f}%)")
        except Exception as e:
            print(f"{name:28s} failed: {type(e).__name__}: {str(e)[:80]}")
        del m
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
