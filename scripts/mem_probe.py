"""显存泄漏探针：复刻 slm.train 的一个训练 step，逐步采样 CUDA 显存。

用法：
  .venv\\Scripts\\python.exe scripts\\mem_probe.py --steps 40 --no-compile
  .venv\\Scripts\\python.exe scripts\\mem_probe.py --steps 20            # 用配置里的 compile
  .venv\\Scripts\\python.exe scripts\\mem_probe.py --mode forward        # 只前向（定位阶段）
  .venv\\Scripts\\python.exe scripts\\mem_probe.py --mode fwd_bwd        # 前向+反向，不优化器

输出：每步一行 JSON，含 allocated/reserved/active/inactive_split/重试次数/
torch 张量总字节（gc 后）等，便于判断是缓存碎片还是引用泄漏。
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import torch
import torch.nn.functional as F

from slm.config import SLMConfig
from slm.data import SampleBatcher, load_samples
from slm.model import SLM
from slm.train import build_depth_sampler, build_optimizers, lr_schedule, sample_depth


def mib(x: float) -> float:
    return round(x / 2**20, 1)


def tensor_bytes() -> tuple[int, int]:
    """返回 (CUDA 上 torch 张量个数, 总字节)；用于查 Python 侧引用泄漏。"""
    n = 0
    total = 0
    for obj in gc.get_objects():
        if type(obj) is torch.Tensor:
            try:
                if obj.is_cuda or obj.device.type == "cuda":
                    n += 1
                    total += obj.numel() * obj.element_size()
            except Exception:
                continue
    return n, total


def dynamo_stats() -> dict:
    """torch.compile 的重编译计数：判断显存增长是否来自 graph 缓存膨胀。"""
    try:
        from torch._dynamo.utils import counters

        return {k: int(v) for k, v in counters.get("stats", {}).items()}
    except Exception:
        return {}


def snapshot(model_bits: dict) -> dict:
    s = torch.cuda.memory_stats()
    out = {
        "alloc": mib(torch.cuda.memory_allocated()),
        "reserved": mib(torch.cuda.memory_reserved()),
        "max_alloc": mib(torch.cuda.max_memory_allocated()),
        "active": mib(s.get("active_bytes.all.current", 0)),
        "inactive_split": mib(s.get("inactive_split_bytes.all.current", 0)),
        "retries": int(s.get("num_alloc_retries", 0)),
        "segments": int(s.get("segment.all.current", 0)),
    }
    out.update(model_bits)
    out["dynamo"] = dynamo_stats()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.toml")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--mode", choices=["full", "fwd_bwd", "forward"], default="full")
    ap.add_argument("--compile", dest="compile", action="store_true", default=None)
    ap.add_argument("--no-compile", dest="compile", action="store_false")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--max-batch-tokens", type=int, default=None)
    ap.add_argument("--grad-accum", type=int, default=None)
    ap.add_argument("--use-checkpoint", dest="use_checkpoint", action="store_true", default=None)
    ap.add_argument("--no-use-checkpoint", dest="use_checkpoint", action="store_false")
    ap.add_argument("--fixed-loops", type=int, default=None, help="固定 loop 步数（默认按配置做深度调度）")
    ap.add_argument("--gc", action="store_true", help="每步后 gc.collect()，区分引用泄漏与缓存")
    ap.add_argument("--empty-cache", action="store_true", help="每步后 empty_cache()，看真实峰值")
    ap.add_argument("--empty-cache-every", type=int, default=0, help="每 N 步 empty_cache() 一次，看缓存能否回收")
    ap.add_argument("--adaptive-cache", action="store_true", help="复刻 train.py：每 25 步在空闲>1GiB 时回收")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    torch._dynamo.config.compiled_autograd = True
    torch._dynamo.config.capture_scalar_outputs = True
    torch.set_float32_matmul_precision("high")

    cfg = SLMConfig.load(args.config)
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.max_batch_tokens is not None:
        cfg.max_batch_tokens = args.max_batch_tokens
    if args.grad_accum is not None:
        cfg.grad_accum_steps = args.grad_accum
    if args.use_checkpoint is not None:
        cfg.use_checkpoint = args.use_checkpoint
    compile_model = cfg.compile if args.compile is None else args.compile

    device = "cuda"
    torch.manual_seed(cfg.seed)

    tok, msk, offsets, meta = load_samples(cfg.data_dir)
    batcher = SampleBatcher(tok, msk, offsets, cfg.batch_size, cfg.max_batch_tokens, cfg.align, cfg.seed)
    model = SLM(cfg).to(device)
    model.loop.moe._acc_counts = None
    muon, adamw = build_optimizers(model, cfg)
    if compile_model:
        model.loop.compile_block()

    schedule_depth = cfg.depth_schedule
    depth_low = min(max(1, cfg.depth_min), cfg.max_loop)
    depth_sampler = build_depth_sampler(cfg)
    accum = max(1, cfg.grad_accum_steps)

    rows = []
    print(json.dumps({"event": "start", "batch_size": cfg.batch_size, "max_batch_tokens": cfg.max_batch_tokens,
                      "accum": accum, "use_checkpoint": cfg.use_checkpoint, "compile": compile_model,
                      "mode": args.mode, "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 1)},
                     ensure_ascii=False), flush=True)

    t0 = time.time()
    for step in range(args.steps):
        loops = args.fixed_loops if args.fixed_loops else sample_depth(cfg, schedule_depth, depth_sampler, depth_low)
        model.loop.moe._acc_counts = None
        lr = cfg.lr * lr_schedule(step, cfg.warmup_steps, cfg.max_steps, cfg.min_lr / cfg.lr, cfg.warmup_start_ratio)
        if args.mode != "forward":
            for g in muon.param_groups:
                g["lr"] = lr
            for g in adamw.param_groups:
                g["lr"] = lr
            muon.zero_grad()
            adamw.zero_grad()
        t = time.time()
        B = L = 0
        for _ in range(accum):
            indices = batcher.next_batch()
            tok_np, msk_np = batcher.collate(indices)
            tokens = torch.from_numpy(tok_np).to(device, dtype=torch.int64, non_blocking=True)
            mask = torch.from_numpy(msk_np).to(device, non_blocking=True)
            B, L = tokens.shape
            Lp = L // cfg.patch_size
            patch_mask = mask[:, : Lp * cfg.patch_size].view(B, Lp, cfg.patch_size).any(dim=-1).float()
            model.loop.moe._token_mask = patch_mask
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(tokens, loop_steps=loops)
                shift = logits[:, :-1].float()
                target = tokens[:, 1:]
                ce = F.cross_entropy(shift.reshape(-1, cfg.vocab_size), target.reshape(-1), reduction="none")
                ce = ce.view(B, -1)
                lm_mask = mask[:, 1:]
                loss = (ce * lm_mask).sum() / lm_mask.sum().clamp(min=1)
            if args.mode != "forward":
                (loss / accum).backward()
                if args.mode == "full":
                    pass
        if args.mode == "full":
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            muon.step()
            adamw.step()
            if model.loop.moe._acc_counts is not None:
                with torch.no_grad():
                    model.loop.moe.update_bias(model.loop.moe._acc_counts)
        if args.gc:
            gc.collect()
        if args.empty_cache or (args.empty_cache_every and step and step % args.empty_cache_every == 0):
            torch.cuda.empty_cache()
        if args.adaptive_cache and step % 10 == 0 and torch.cuda.memory_reserved() - torch.cuda.memory_allocated() > 256 << 20:
            torch.cuda.empty_cache()
        n_t, b_t = tensor_bytes() if args.gc else (0, 0)
        row = snapshot({"step": step, "loops": loops, "B": B, "L": L, "tensors": n_t, "tensor_MiB": mib(b_t)})
        row["ms"] = round((time.time() - t) * 1000)
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    print(json.dumps({"event": "done", "elapsed_s": round(time.time() - t0, 1)}, ensure_ascii=False), flush=True)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()