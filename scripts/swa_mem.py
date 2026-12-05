"""单点测量：前端 SWA 在长序列下的峰值显存（window=8 却算 LxL 稠密）。"""
import os
import sys

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
import torch

from slm.attention import SlidingWindowAttention
from slm.config import SLMConfig

cfg = SLMConfig.load("config/config.toml")
dev = "cuda"
m = SlidingWindowAttention(cfg).to(dev)
rope = None
for L in (1024, 2048, 4096, 6144, 8192):
    B = 1
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    x = torch.randn(B, L, cfg.d_model, device=dev, requires_grad=True)
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = m(x)
            loss = y.float().pow(2).mean()
        loss.backward()
        peak = torch.cuda.max_memory_allocated()
        print(f"L={L}: peak={peak/2**20:.0f}MiB  delta={ (peak-base)/2**20:.0f}MiB  ok")
    except torch.OutOfMemoryError:
        peak = torch.cuda.max_memory_allocated()
        print(f"L={L}: OOM  peak={peak/2**20:.0f}MiB")
        torch.cuda.empty_cache()
    sys.stdout.flush()