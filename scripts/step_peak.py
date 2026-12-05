"""单步峰值显存：给定 B/L/loops 跑一次 forward+backward+step，报告峰值。"""
from __future__ import annotations

import argparse
import os

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import torch
import torch.nn.functional as F

from slm.config import SLMConfig
from slm.model import SLM
from slm.train import build_optimizers


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--len", type=int, default=3504)
    ap.add_argument("--loops", type=int, default=16)
    ap.add_argument("--use-checkpoint", action="store_true")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--config", default="config/config.toml")
    args = ap.parse_args()

    cfg = SLMConfig.load(args.config)
    cfg.use_checkpoint = args.use_checkpoint
    B, L, loops = args.batch, args.len, args.loops
    assert L % cfg.patch_size == 0
    model = SLM(cfg).cuda()
    muon, adamw = build_optimizers(model, cfg)
    if not args.no_compile:
        model.loop.compile_block()
    tokens = torch.randint(0, cfg.vocab_size, (B, L), device="cuda", dtype=torch.int64)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(tokens, loop_steps=loops)
            ce = F.cross_entropy(logits[:, :-1].float().reshape(-1, cfg.vocab_size), tokens[:, 1:].reshape(-1))
        ce.backward()
        muon.step()
        adamw.step()
        print(
            f"B={B} L={L} loops={loops} checkpoint={args.use_checkpoint} compile={not args.no_compile}: "
            f"peak={torch.cuda.max_memory_allocated()/2**20:.0f}MiB reserved={torch.cuda.memory_reserved()/2**20:.0f}MiB ok"
        )
    except torch.cuda.OutOfMemoryError as exc:
        print(f"B={B} L={L} loops={loops} checkpoint={args.use_checkpoint}: OOM ({exc.__class__.__name__})")


if __name__ == "__main__":
    main()