"""训练循环：mmap 数据 + Muon/AdamW + bf16 AMP + warmup/cosine + TensorBoard + 断点续炼 + 滚动检查点。"""

from __future__ import annotations

import argparse
import math
import random
import signal
from collections.abc import Callable
from pathlib import Path
from types import FrameType, TracebackType
from typing import Any, cast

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


def expected_loop_count(exits, patch_mask):
    """按早退概率估计当前 batch 的平均 loop 次数（token 期望，patch mask 加权；未退出按 max_loop 计）。"""
    base = exits[0].float()
    stay = torch.ones_like(base)
    cost = torch.zeros_like(base)
    for t, e in enumerate(exits):
        p = torch.sigmoid(e.float())
        cost = cost + (t + 1) * stay * p
        stay = stay * (1 - p)
    cost = cost + len(exits) * stay
    return (cost * patch_mask).sum() / patch_mask.sum().clamp(min=1)


def lr_schedule(step, warmup, max_steps, min_lr_ratio, warmup_start_ratio=0.0):
    if step < warmup:
        # 从 warmup_start_ratio 线性涨到 1.0，而不是从 0 起涨
        progress = step / max(1, warmup)
        return warmup_start_ratio + (1.0 - warmup_start_ratio) * progress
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
    payload = {
        "step": step,
        "model": model.state_dict(),
        "muon": muon.state_dict(),
        "adamw": adamw.state_dict(),
        "config": cfg.to_dict(),
    }
    # 先写临时文件再原子替换，避免中断时留下半个 ckpt
    tmp_path = ckpt_path.with_name(ckpt_path.name + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(ckpt_path)
    if cfg.save_config_copy:
        (ckpt_dir / f"config_{step:07d}.toml").write_text(cfg.to_toml(), encoding="utf-8")
    ckpts = sorted(ckpt_dir.glob("ckpt_*.pt"))
    for old in ckpts[:-keep_last_k]:
        tag = old.stem.split("_")[1]
        old.unlink(missing_ok=True)
        (ckpt_dir / f"config_{tag}.toml").unlink(missing_ok=True)
        (ckpt_dir / f"config_{tag}.json").unlink(missing_ok=True)


class _InterruptGuard:
    """Ctrl+C 保护：首次中断只置位，等当前 step 跑完后保存检查点再退出；再次中断立即抛 KeyboardInterrupt。"""

    def __init__(self) -> None:
        self.requested = False
        self._previous: Any = None

    def _handle(self, signum: int, frame: FrameType | None) -> None:
        if self.requested:
            raise KeyboardInterrupt
        self.requested = True
        print(
            "\n[ctrl-c] 收到中断：当前 step 结束后保存检查点并退出；再按一次 Ctrl+C 立即中断。",
            flush=True,
        )

    def __enter__(self) -> _InterruptGuard:
        self._previous = signal.signal(signal.SIGINT, self._handle)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        signal.signal(signal.SIGINT, self._previous)


def main():
    # dynamo 特性（compile 时生效）；eager 下无害
    torch._dynamo.config.compiled_autograd = True
    torch._dynamo.config.capture_scalar_outputs = True
    torch.set_float32_matmul_precision("high")

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config", type=str, default=None, help="配置文件（.toml 或 .json；默认 config/config.toml 存在时使用）"
    )
    ap.add_argument("--data", type=str, default=None, help="覆盖配置里的 data_dir")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--save-every", type=int, default=None, help="每多少步保存一次检查点（<=0 关闭周期保存）")
    ap.add_argument("--probe-every", type=int, default=None, help="每隔多少步打印平均 loop 次数（<=0 关闭）")
    ap.add_argument("--ckpt", type=str, default=None, help="resume checkpoint 路径")
    ap.add_argument("--compile", action="store_true")
    args = ap.parse_args()

    default_config = Path("config/config.toml")
    cfg_path = Path(args.config) if args.config else (default_config if default_config.is_file() else None)
    cfg = SLMConfig.load(cfg_path) if cfg_path else SLMConfig()
    print(f"配置来源: {cfg_path if cfg_path else 'SLMConfig 默认值'}")
    if args.data:
        cfg.data_dir = args.data
    if args.max_steps:
        cfg.max_steps = args.max_steps
    if args.batch_size:
        cfg.batch_size = args.batch_size
    if args.save_every is not None:
        cfg.save_every = args.save_every
    if args.probe_every is not None:
        cfg.probe_every = args.probe_every

    set_seed(cfg.seed)
    device = "cuda"

    tok, msk, meta = load_blocks(cfg.data_dir)
    n_blocks = meta["n_blocks"]

    model = SLM(cfg).to(device)
    run_model: Callable[..., Any] = model
    model.loop.moe._acc_counts = None
    muon, adamw = build_optimizers(model, cfg)
    start_step = 0
    if args.ckpt:
        data = torch.load(args.ckpt, map_location="cpu")
        model.load_state_dict(data["model"])
        muon.load_state_dict(data["muon"])
        adamw.load_state_dict(data["adamw"])
        start_step = int(data["step"]) + 1
        print(f"从 {args.ckpt} 续炼，起始 step {start_step}")

    if args.compile:
        run_model = cast(Callable[..., Any], torch.compile(model, mode="max-autotune"))

    writer = SummaryWriter(log_dir=str(Path(cfg.ckpt_dir) / "tb"))
    interrupt = _InterruptGuard()
    last_step = start_step - 1
    saved_step: int | None = None

    def save_at(step: int) -> None:
        nonlocal saved_step
        save_checkpoint(model, muon, adamw, step, cfg, cfg.ckpt_dir, cfg.keep_last_k)
        saved_step = step
        print(f"[ckpt] step {step} 已保存到 {Path(cfg.ckpt_dir) / f'ckpt_{step:07d}.pt'}", flush=True)

    interrupted = False
    try:
        with interrupt:
            for step in range(start_step, cfg.max_steps):
                if interrupt.requested:
                    break
                model.loop.moe._acc_counts = None  # 本步清零
                idx = np.random.randint(0, n_blocks, cfg.batch_size)
                tokens = torch.from_numpy(tok[idx]).to(device, dtype=torch.int64, non_blocking=True)
                mask = torch.from_numpy(msk[idx]).to(device, non_blocking=True)

                B, L = tokens.shape
                Lp = L // cfg.patch_size
                patch_mask = mask[:, : Lp * cfg.patch_size].view(B, Lp, cfg.patch_size).any(dim=-1).float()

                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits, exits = run_model(tokens, return_exits=True)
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

                lr = cfg.lr * lr_schedule(
                    step, cfg.warmup_steps, cfg.max_steps, cfg.min_lr / cfg.lr, cfg.warmup_start_ratio
                )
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
                    print(
                        f"step {step}: loss={loss.item():.4f} ce={loss_ce.item():.4f} "
                        f"exit={loss_exit.item():.4f} lr={lr:.2e}",
                        flush=True,
                    )

                # 小探针：当前 batch 的平均 loop 次数（早退期望）
                if cfg.probe_every > 0 and step % cfg.probe_every == 0:
                    with torch.no_grad():
                        avg_loop = float(expected_loop_count(exits, patch_mask))
                    print(
                        f"[probe] step {step}: 平均 loop 次数 = {avg_loop:.3f}（max_loop={cfg.max_loop}）",
                        flush=True,
                    )
                    writer.add_scalar("probe/avg_loop", avg_loop, step)

                last_step = step  # step 已完整跑完，可安全保存
                if cfg.save_every > 0 and step > 0 and step % cfg.save_every == 0:
                    save_at(step)
    except KeyboardInterrupt:
        interrupted = True
        print("\n[ctrl-c] 立即中断：保存最近一个完整 step 的检查点。", flush=True)

    try:
        # 正常结束或中断：保存最后一个完整 step（已保存过则不重复）
        final_step = last_step if (interrupt.requested or interrupted) else cfg.max_steps - 1
        if final_step >= start_step and final_step != saved_step:
            save_at(final_step)
    except KeyboardInterrupt:
        print("\n[ctrl-c] 保存被中断：已写入的检查点不受影响，之后可用 --ckpt 续炼。", flush=True)
    finally:
        writer.close()

    if interrupt.requested or interrupted:
        if saved_step is not None:
            ckpt_path = Path(cfg.ckpt_dir) / f"ckpt_{saved_step:07d}.pt"
            print(f"[ctrl-c] 训练已中断：检查点停在 step {saved_step}，可用 --ckpt {ckpt_path} 续炼。")
        elif last_step >= start_step:
            print(f"[ctrl-c] 训练已中断于 step {last_step}，但本轮检查点未保存成功。")
        else:
            print("[ctrl-c] 训练已中断：还没有完整跑完一个 step，未保存检查点。")


if __name__ == "__main__":
    main()
