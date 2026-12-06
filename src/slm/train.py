"""训练循环：mmap 数据 + Muon/AdamW + bf16 AMP + warmup/cosine + TensorBoard + 断点续炼 + 滚动检查点。"""

from __future__ import annotations

import argparse
import math
import random
import signal
from pathlib import Path
from types import FrameType, TracebackType
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from .config import SLMConfig
from .data import SampleBatcher, load_samples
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


def lr_schedule(step, warmup, max_steps, min_lr_ratio, warmup_start_ratio=0.0):
    if step < warmup:
        # 从 warmup_start_ratio 线性涨到 1.0，而不是从 0 起涨
        progress = step / max(1, warmup)
        return warmup_start_ratio + (1.0 - warmup_start_ratio) * progress
    p = min(1.0, (step - warmup) / max(1, max_steps - warmup))
    return min_lr_ratio + 0.5 * (1 + math.cos(math.pi * p)) * (1 - min_lr_ratio)


def build_depth_sampler(cfg):
    """解析 [adaptive].depth_weights（如 "8:1, 16:4"）；空返回 None（均匀采样）。"""
    spec = cfg.depth_weights.strip()
    if not spec:
        return None
    low = min(max(1, cfg.depth_min), cfg.max_loop)
    weights: dict[int, float] = {}
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            depth_str, weight_str = item.split(":")
            depth, weight = int(depth_str), float(weight_str)
        except ValueError as exc:
            raise ValueError(f"depth_weights 格式错误: {item!r}（应为 深度:权重，如 8:1, 16:4）") from exc
        if not low <= depth <= cfg.max_loop:
            raise ValueError(f"depth_weights 深度 {depth} 超出范围 [{low}, {cfg.max_loop}]")
        if weight < 0:
            raise ValueError(f"depth_weights 深度 {depth} 的权重不能为负")
        if depth in weights:
            raise ValueError(f"depth_weights 深度 {depth} 重复定义")
        weights[depth] = weight
    if not weights or sum(weights.values()) <= 0:
        raise ValueError("depth_weights 至少需要一个正权重")
    depths = sorted(weights)
    return depths, [weights[d] for d in depths]


def sample_depth(cfg, schedule: bool, sampler, low: int) -> int:
    if not schedule:
        return cfg.max_loop
    if sampler is None:
        return random.randint(low, cfg.max_loop)
    depths, weights = sampler
    return random.choices(depths, weights=weights, k=1)[0]


# 不做 weight decay 的参数：路由 / 尺度 / 加性偏置类。
#   - loop.mhc.*：把 H_pre/H_post/H_res 压向 0 等于压向均匀，各流多样性直接被抹掉
#     （小模型 300 步实测 flow_diff 从 0.50 掉到 0.064，全是 wd 在拉）；
#   - step_emb / exit_emb：加性偏置，衰减等于把深度/退出信号抹平；
#   - byte_gate：门控 logit，衰减等于把它固定推向 sigmoid(0)=0.5；
#   - 1-D 参数（norm gain、bias）：常规做法不衰减。
_NO_DECAY_PREFIXES = ("loop.mhc.", "loop.step_emb", "loop.exit_emb", "loop.exit_head", "byte_gate")


def _no_decay(name: str, p: torch.nn.Parameter) -> bool:
    return p.dim() < 2 or name.startswith(_NO_DECAY_PREFIXES)


def build_optimizers(model, cfg):
    muon_p, adamw_p = [], []
    no_decay: set[int] = set()
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if _no_decay(name, p):
            no_decay.add(id(p))
        # MoE 专家权重按专家拼接成 (E*d, m) 大矩阵：Muon 的整体正交化既不符合
        # 逐专家语义，NS 迭代也吃算力，故交给 AdamW。
        is_moe_expert = name.startswith("loop.moe.w_")
        if p.dim() == 2 and not name.startswith("embed") and "exit_head" not in name and not is_moe_expert:
            muon_p.append(p)
        else:
            adamw_p.append(p)

    def groups_of(params: list[torch.nn.Parameter]) -> list[dict]:
        """按是否衰减拆成 param group；空组不传，避免优化器报错。"""
        decay = [p for p in params if id(p) not in no_decay]
        keep = [p for p in params if id(p) in no_decay]
        groups: list[dict] = []
        if decay:
            groups.append({"params": decay, "weight_decay": cfg.weight_decay})
        if keep:
            groups.append({"params": keep, "weight_decay": 0.0})
        return groups

    muon = torch.optim.Muon(groups_of(muon_p), lr=cfg.lr)
    adamw = torch.optim.AdamW(groups_of(adamw_p), lr=cfg.lr, betas=(0.9, 0.95), fused=True)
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
    ckpts = sorted(ckpt_dir.glob("ckpt_*.pt"))
    for old in ckpts[:-keep_last_k]:
        old.unlink(missing_ok=True)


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
    ap.add_argument("--ckpt", type=str, default=None, help="resume checkpoint 路径")
    ap.add_argument(
        "--compile", action="store_true", default=None, help="编译单次 loop block；默认取配置 [train].compile"
    )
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
    compile_model = args.compile if args.compile is not None else cfg.compile

    set_seed(cfg.seed)
    device = "cuda"

    tok, msk, offsets, meta = load_samples(cfg.data_dir)
    if meta["max_len"] != cfg.max_len or meta["align"] != cfg.align:
        raise ValueError(
            f"数据配置不匹配: 数据 max_len={meta['max_len']} align={meta['align']}，"
            f"配置 max_len={cfg.max_len} align={cfg.align}；请用同一配置重新预处理"
        )
    batcher = SampleBatcher(tok, msk, offsets, cfg.batch_size, cfg.max_batch_tokens, cfg.align, cfg.seed)
    print(
        f"样本: {meta['n_samples']} 条，turn 对齐 {meta['align']}，"
        f"batch_size<={cfg.batch_size}，token 预算 {cfg.max_batch_tokens}"
    )

    model = SLM(cfg).to(device)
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

    if compile_model:
        # 单 block 会在一训练步内被调用多次；max-autotune 的 CUDA Graphs 会覆盖累积梯度，故关掉
        model.loop.compile_block()

    writer = SummaryWriter(log_dir=str(Path(cfg.ckpt_dir) / "tb"))
    # 配置副本只在训练开始时写一份（不随 checkpoint 滚动，也不覆盖）：续炼时保留最初那份，
    # ckpt 内部已内嵌 config dict，磁盘上这份只是给人看/做 diff。
    if cfg.save_config_copy:
        cfg_root = Path(cfg.ckpt_dir)
        cfg_root.mkdir(parents=True, exist_ok=True)
        cfg_copy = cfg_root / "config.toml"
        if not cfg_copy.exists():
            cfg_copy.write_text(cfg.to_toml(), encoding="utf-8")
    interrupt = _InterruptGuard()
    last_step = start_step - 1
    saved_step: int | None = None

    want_exits = cfg.train_exit_head
    if want_exits and cfg.depth_schedule:
        print("注意: train_exit_head=True，已禁用深度调度（exit 头只在满深度下训练）。")
    schedule_depth = cfg.depth_schedule and not want_exits
    depth_low = min(max(1, cfg.depth_min), cfg.max_loop) if schedule_depth else cfg.max_loop
    depth_sampler = build_depth_sampler(cfg) if schedule_depth else None
    if schedule_depth:
        if depth_sampler is None:
            print(f"深度调度: 每批随机 loop 步数 [{depth_low}, {cfg.max_loop}]（均匀）")
        else:
            print(f"深度调度: 按权重采样 {dict(zip(*depth_sampler, strict=True))}")
    if compile_model:
        print("torch.compile: 开启（单 loop block）")

    def save_at(step: int) -> None:
        nonlocal saved_step
        save_checkpoint(model, muon, adamw, step, cfg, cfg.ckpt_dir, cfg.keep_last_k)
        saved_step = step
        print(f"[ckpt] step {step} 已保存到 {Path(cfg.ckpt_dir) / f'ckpt_{step:07d}.pt'}", flush=True)

    accum = max(1, cfg.grad_accum_steps)
    if accum > 1:
        print(f"梯度累积: 每 {accum} 个 micro-batch 一次优化步（等效 batch = {cfg.batch_size * accum}）")

    interrupted = False
    try:
        with interrupt:
            for step in range(start_step, cfg.max_steps):
                if interrupt.requested:
                    break
                loops = sample_depth(cfg, schedule_depth, depth_sampler, depth_low)
                model.loop.moe._acc_counts = None  # 本步清零
                log_now = step % cfg.log_every == 0 or step < 3
                model.loop.track_flow_diff = log_now  # 只在记日志的步统计 n 流差异

                # 学习率按优化步推进（累积的 k 个 micro-batch 共用一个 lr）
                lr = cfg.lr * lr_schedule(
                    step, cfg.warmup_steps, cfg.max_steps, cfg.min_lr / cfg.lr, cfg.warmup_start_ratio
                )
                for g in muon.param_groups:
                    g["lr"] = lr
                for g in adamw.param_groups:
                    g["lr"] = lr
                muon.zero_grad()
                adamw.zero_grad()

                loss_sum = torch.zeros((), device=device)
                ce_sum = torch.zeros((), device=device)
                exit_sum: torch.Tensor | None = None

                for _ in range(accum):
                    indices = batcher.next_batch()
                    tok_np, msk_np = batcher.collate(indices)
                    tokens = torch.from_numpy(tok_np).to(device, dtype=torch.int64, non_blocking=True)
                    mask = torch.from_numpy(msk_np).to(device, non_blocking=True)

                    B, L = tokens.shape
                    Lp = L // cfg.patch_size
                    patch_mask = mask[:, : Lp * cfg.patch_size].view(B, Lp, cfg.patch_size).any(dim=-1).float()
                    model.loop.moe._token_mask = patch_mask  # PAD 不参与专家负载统计

                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        if want_exits:
                            logits, exits = model(tokens, return_exits=True, loop_steps=loops)
                            loss_exit = compute_exit_loss(exits, patch_mask)
                        else:
                            logits = model(tokens, loop_steps=loops)
                            loss_exit = None
                        shift = logits[:, :-1].float()
                        target = tokens[:, 1:]
                        ce = F.cross_entropy(shift.reshape(-1, cfg.vocab_size), target.reshape(-1), reduction="none")
                        ce = ce.view(B, -1)
                        lm_mask = mask[:, 1:]
                        loss_ce = (ce * lm_mask).sum() / lm_mask.sum().clamp(min=1)
                        loss = loss_ce if loss_exit is None else loss_ce + cfg.exit_lambda * loss_exit

                    (loss / accum).backward()
                    loss_sum += loss.float().detach()
                    ce_sum += loss_ce.float().detach()
                    if loss_exit is not None:
                        exit_sum = loss_exit.float().detach() if exit_sum is None else exit_sum + loss_exit.float().detach()

                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                muon.step()
                adamw.step()

                # 负载均衡 bias 动态更新（无 aux loss；counts 已跨 micro-batch 累加）
                if model.loop.moe._acc_counts is not None:
                    with torch.no_grad():
                        model.loop.moe.update_bias(model.loop.moe._acc_counts)

                if log_now:
                    avg_loss = (loss_sum / accum).item()
                    avg_ce = (ce_sum / accum).item()
                    writer.add_scalar("loss", avg_loss, step)
                    writer.add_scalar("loss_ce", avg_ce, step)
                    writer.add_scalar("loops", loops, step)
                    writer.add_scalar("lr", lr, step)
                    writer.add_scalar("grad_norm", float(grad_norm), step)
                    bgate = float(torch.sigmoid(model.byte_gate).mean())
                    writer.add_scalar("byte_gate", bgate, step)
                    flow_diff = model.loop.flow_diff
                    if flow_diff is not None:
                        writer.add_scalar("flow_diff", flow_diff, step)
                    msg = (
                        f"step {step}: loss={avg_loss:.4f} ce={avg_ce:.4f} loops={loops} "
                        f"gnorm={float(grad_norm):.2f} bgate={bgate:.3f}"
                    )
                    if flow_diff is not None:
                        msg += f" fdiff={flow_diff:.3f}"
                    if exit_sum is not None:
                        avg_exit = (exit_sum / accum).item()
                        writer.add_scalar("loss_exit", avg_exit, step)
                        msg += f" exit={avg_exit:.4f}"
                    print(f"{msg} lr={lr:.2e}", flush=True)

                last_step = step  # 本优化步已完整跑完，可安全保存
                # 变长 batch 下 caching allocator 的空闲块只增不减（碎片，不是泄漏）；
                # 空闲显存超阈值时主动回收，避免长跑 reserved 爬满导致 OOM。
                if step % 10 == 0 and torch.cuda.memory_reserved() - torch.cuda.memory_allocated() > 256 << 20:
                    torch.cuda.empty_cache()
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
