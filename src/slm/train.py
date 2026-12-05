"""训练循环：mmap 数据 + Muon/AdamW + bf16 AMP + warmup/cosine + TensorBoard + 断点续炼 + 滚动检查点。"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from .config import SLMConfig
from .data import load_blocks
from .model import SLM


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_exit_loss(exits, patch_mask):
    """PonderNet 早退正则：期望步数（越小越早退）。exits: list[(B,Lp)] logits。"""
    stay = torch.ones_like(exits[0])
    cost = torch.zeros_like(exits[0])
    for t, e in enumerate(exits):
        p = torch.sigmoid(e.float())
        cost = cost + (t + 1) * stay * p
        stay = stay * (1 - p)
    cost = cost + (len(exits) + 1) * stay  # 从未退出的惩罚
    return (cost * patch_mask).sum() / patch_mask.sum().clamp(min=1)


def lr_schedule(step, warmup, max_steps, min_lr_ratio):
    if step < warmup:
        return step / max(1, warmup)
    p = min(1.0, (step - warmup) / max(1, max_steps - warmup))
    return min_lr_ratio + 0.5 * (1 + math.cos(math.pi * p)) * (1 - min_lr_ratio)


def build_optimizers(model, cfg):
    muon_p, adamw_p = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.dim() == 2 and not name.startswith("embed") and "exit_head" not in name:
            muon_p.append(p)
        else:
            adamw_p.append(p)
    muon = torch.optim.Muon(muon_p, lr=cfg.lr, weight_decay=cfg.weight_decay)
    adamw = torch.optim.AdamW(adamw_p, lr=cfg.lr, weight_decay=cfg.weight_decay, betas=(0.9, 0.95), fused=True)
    return muon, adamw


def save_checkpoint(model, muon, adamw, step, cfg, ckpt_dir, keep_last_k):
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"ckpt_{step:07d}.pt"
    torch.save({
        "step": step,
        "model": model.state_dict(),
        "muon": muon.state_dict(),
        "adamw": adamw.state_dict(),
        "config": cfg.to_dict(),
    }, ckpt_path)
    (ckpt_dir / f"config_{step:07d}.json").write_text(
        json.dumps(cfg.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    ckpts = sorted(ckpt_dir.glob("ckpt_*.pt"))
    for old in ckpts[:-keep_last_k]:
        tag = old.stem.split("_")[1]
        old.unlink(missing_ok=True)
        (ckpt_dir / f"config_{tag}.json").unlink(missing_ok=True)


def main():
    # dynamo 特性（compile 时生效）；eager 下无害
    torch._dynamo.config.compiled_autograd = True
    torch._dynamo.config.capture_scalar_outputs = True
    torch.set_float32_matmul_precision("high")

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default=None)
    ap.add_argument("--data", type=str, default="data")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--ckpt", type=str, default=None, help="resume checkpoint 路径")
    ap.add_argument("--compile", action="store_true")
    args = ap.parse_args()

    cfg = SLMConfig.load(args.config) if args.config else SLMConfig()
    cfg.data_dir = args.data
    if args.max_steps:
        cfg.max_steps = args.max_steps
    if args.batch_size:
        cfg.batch_size = args.batch_size

    set_seed(cfg.seed)
    device = "cuda"

    tok, msk, meta = load_blocks(cfg.data_dir)
    n_blocks = meta["n_blocks"]

    model = SLM(cfg).to(device)
    model.loop.moe._acc_counts = None
    muon, adamw = build_optimizers(model, cfg)
    start_step = 0
    if args.ckpt:
        data = torch.load(args.ckpt, map_location="cpu")
        model.load_state_dict(data["model"])
        muon.load_state_dict(data["muon"])
        adamw.load_state_dict(data["adamw"])
        start_step = data["step"] + 1

    if args.compile:
        model = torch.compile(model)

    writer = SummaryWriter(log_dir=str(Path(cfg.ckpt_dir) / "tb"))

    for step in range(start_step, cfg.max_steps):
        model.loop.moe._acc_counts = None  # 本步清零
        idx = np.random.randint(0, n_blocks, cfg.batch_size)
        tokens = torch.from_numpy(tok[idx].astype(np.int64)).to(device)
        mask = torch.from_numpy(msk[idx]).to(device)

        B, L = tokens.shape
        Lp = L // cfg.patch_size
        patch_mask = mask[:, : Lp * cfg.patch_size].view(B, Lp, cfg.patch_size).any(dim=-1).float()

        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, exits = model(tokens, return_exits=True)
            shift = logits[:, :-1].float()
            target = tokens[:, 1:]
            ce = F.cross_entropy(shift.reshape(-1, cfg.vocab_size), target.reshape(-1), reduction="none")
            ce = ce.view(B, -1)
            lm_mask = mask[:, 1:]
            loss_ce = (ce * lm_mask).sum() / lm_mask.sum().clamp(min=1)
            loss_exit = compute_exit_loss(exits, patch_mask)
            loss = loss_ce + cfg.exit_lambda * loss_exit

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
        muon.step()
        adamw.step()
        muon.zero_grad()
        adamw.zero_grad()

        lr = cfg.lr * lr_schedule(step, cfg.warmup_steps, cfg.max_steps, cfg.min_lr / cfg.lr)
        for g in muon.param_groups:
            g["lr"] = lr
        for g in adamw.param_groups:
            g["lr"] = lr

        # 负载均衡 bias 动态更新（无 aux loss）
        if model.loop.moe._acc_counts is not None:
            with torch.no_grad():
                model.loop.moe.update_bias(model.loop.moe._acc_counts)

        if step % cfg.log_every == 0 or step < 3:
            writer.add_scalar("loss", loss.item(), step)
            writer.add_scalar("loss_ce", loss_ce.item(), step)
            writer.add_scalar("loss_exit", loss_exit.item(), step)
            writer.add_scalar("lr", lr, step)
            print(f"step {step}: loss={loss.item():.4f} ce={loss_ce.item():.4f} exit={loss_exit.item():.4f} lr={lr:.2e}")

        if step > 0 and step % 1000 == 0:
            save_checkpoint(model, muon, adamw, step, cfg, cfg.ckpt_dir, cfg.keep_last_k)

    save_checkpoint(model, muon, adamw, cfg.max_steps - 1, cfg, cfg.ckpt_dir, cfg.keep_last_k)
    writer.close()


if __name__ == "__main__":
    main()
