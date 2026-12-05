"""exit 头校准：冻结主干，跑满 max_loop 缓存每步状态，按各深度 LM 质量标注「最早可停深度」，只训 exit_head/exit_emb。"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from .config import SLMConfig
from .data import SampleBatcher, load_samples
from .model import SLM

_CKPT_RE = re.compile(r"ckpt_\d+")


def latest_ckpt(ckpt_dir: str | Path) -> Path:
    """找最新的训练 ckpt（排除 *_exitcal 校准产物）。"""
    ckpts = sorted(p for p in Path(ckpt_dir).glob("ckpt_*.pt") if _CKPT_RE.fullmatch(p.stem))
    if not ckpts:
        raise FileNotFoundError(f"{ckpt_dir} 下没有 ckpt_*.pt")
    return ckpts[-1]


def default_config_path() -> Path | None:
    p = Path("config/config.toml")
    return p if p.is_file() else None


def patch_ce(logits: torch.Tensor, tokens: torch.Tensor, patch_size: int) -> torch.Tensor:
    """每个 patch 的平均 byte CE（logit[i] 预测 token[i+1]）。"""
    b, length, vocab = logits.shape
    lp = length // patch_size
    ce = F.cross_entropy(logits[:, :-1].reshape(-1, vocab), tokens[:, 1:].reshape(-1), reduction="none")
    ce = ce.view(b, length - 1).float()
    target_patch = torch.arange(1, length, device=tokens.device) // patch_size
    sums = torch.zeros(b, lp, device=ce.device, dtype=ce.dtype)
    sums.index_add_(1, target_patch, ce)
    counts = torch.bincount(target_patch, minlength=lp).clamp(min=1).to(ce.dtype)
    return sums / counts


def parse_depths(text: str | None, max_loop: int) -> list[int]:
    if text:
        raw = [int(x) for x in text.replace(" ", "").split(",") if x]
    else:
        raw = [max_loop // 8, max_loop // 4, max_loop // 2, max_loop]
    return sorted({min(max(1, d), max_loop) for d in raw} | {max_loop})


def load_model(ckpt_path: Path, device: str) -> tuple[SLM, SLMConfig, Any]:
    payload = torch.load(ckpt_path, map_location="cpu")
    cfg = SLMConfig.from_dict(payload["config"])
    model = SLM(cfg).to(device)
    model.load_state_dict(payload["model"])
    model.eval()
    return model, cfg, payload


def calibrate(
    model: SLM,
    cfg: SLMConfig,
    batcher: SampleBatcher,
    device: str,
    steps: int,
    lr: float,
    depths: list[int],
    delta: float,
    log_every: int,
    compile_model: bool = False,
) -> dict[str, Any]:
    """按「相对满深度 CE 的容差」标注每个 patch 的最早可停深度，只训练 exit head。"""
    for p in model.parameters():
        p.requires_grad_(False)
    head_params = [*model.loop.exit_head.parameters(), model.loop.exit_emb]
    for p in head_params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(head_params, lr=lr, weight_decay=0.0)

    patch_size = cfg.patch_size
    min_loop = max(1, cfg.min_loop)
    max_loop = cfg.max_loop
    amp_device = "cuda" if device.startswith("cuda") else "cpu"
    if compile_model:
        encode = torch.compile(model.encode, mode="max-autotune-no-cudagraphs")
        decode = torch.compile(model.decode, mode="max-autotune-no-cudagraphs")
        model.loop.compile_block()
        print("[calibrate] 已编译 encode / loop block / decode", flush=True)
    else:
        encode = model.encode
        decode = model.decode
    label_hist = torch.zeros(max_loop + 1, dtype=torch.long)
    label_sum = 0.0
    label_cnt = 0
    loss_sum = 0.0

    for it in range(steps):
        indices = batcher.next_batch()
        tok_np, msk_np = batcher.collate(indices)
        tokens = torch.from_numpy(tok_np).to(device, dtype=torch.int64, non_blocking=True)
        mask = torch.from_numpy(msk_np).to(device, non_blocking=True)
        b, length = tokens.shape
        lp = length // patch_size
        valid = mask[:, : lp * patch_size].view(b, lp, patch_size).any(dim=-1).float()

        with torch.no_grad(), torch.autocast(amp_device, dtype=torch.bfloat16):
            x_flows = encode(tokens)
            _, states, feats, _ = model.loop(x_flows, collect_states=True)
            ce_full = patch_ce(decode(states[max_loop - 1]), tokens, patch_size)
            labels = torch.full((b, lp), max_loop, dtype=torch.long, device=device)
            for d in depths:
                ce_d = patch_ce(decode(states[d - 1]), tokens, patch_size)
                ok = ce_d <= ce_full + delta
                labels = torch.where(ok, torch.minimum(labels, torch.full_like(labels, d)), labels)
            labels = labels.clamp_min(min_loop)

        logits = torch.stack(
            [model.loop.exit_head(f.float()).squeeze(-1) + model.loop.exit_emb[t].float() for t, f in enumerate(feats)],
            dim=1,
        )  # (B, T, Lp)
        depth_idx = torch.arange(1, len(feats) + 1, device=device).view(1, -1, 1)
        targets = (depth_idx >= labels.unsqueeze(1)).float()
        loss_all = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        loss = (loss_all * valid.unsqueeze(1)).sum() / (valid.sum() * len(feats)).clamp(min=1)

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head_params, 1.0)
        opt.step()

        with torch.no_grad():
            used = labels[valid > 0]
            label_sum += float(used.sum())
            label_cnt += used.numel()
            loss_sum += float(loss)
            label_hist += torch.bincount(used.cpu(), minlength=max_loop + 1)

        if it % 10 == 0 and torch.cuda.memory_reserved() - torch.cuda.memory_allocated() > 256 << 20:
            torch.cuda.empty_cache()
        if (it + 1) % log_every == 0 or it == 0:
            print(
                f"[calibrate] step {it + 1}/{steps}: loss={loss.item():.4f} "
                f"mean_label={label_sum / max(1, label_cnt):.2f}",
                flush=True,
            )

    if label_cnt == 0:
        raise RuntimeError("没有有效 patch token，检查数据/掩码")
    mean_label = label_sum / label_cnt
    hist = (label_hist / label_cnt).tolist()
    print(f"[calibrate] 完成：平均最早可停深度 {mean_label:.2f}（max_loop={max_loop}）")
    print(f"[calibrate] 深度分布: {hist}")
    return {"mean_label": mean_label, "loss": loss_sum / max(1, steps), "depth_hist": hist}


def main():
    if sys.platform != "win32":
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    ap = argparse.ArgumentParser(description="校准 exit 头（冻结主干，只训练 exit_head/exit_emb）")
    ap.add_argument("--ckpt", default=None, help="训练 ckpt；省略则用 ckpt_dir 下最新")
    ap.add_argument("--config", default=None, help="配置文件（仅用于定位 ckpt_dir）")
    ap.add_argument("--data", default=None, help="覆盖 data_dir")
    ap.add_argument("--steps", type=int, default=None, help="校准批次数；默认取配置 [calibration].steps")
    ap.add_argument("--lr", type=float, default=None, help="默认取配置 [calibration].lr")
    ap.add_argument(
        "--batch-size", type=int, default=None, help="默认取配置 [calibration].batch_size（0=沿用 batch_size）"
    )
    ap.add_argument("--depths", default=None, help="decode 深度，如 2,4,8,16；默认取配置 [calibration].depths")
    ap.add_argument("--delta", type=float, default=None, help="默认取配置 [calibration].delta")
    ap.add_argument(
        "--compile", action="store_true", default=None, help="编译主干前向；默认取配置 [calibration].compile"
    )
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--log-every", type=int, default=20)
    args = ap.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("需要 CUDA（或显式 --device cpu，会非常慢）")
    cfg_path = Path(args.config) if args.config else default_config_path()
    if args.ckpt:
        ckpt_path = Path(args.ckpt)
    else:
        ckpt_dir = SLMConfig.load(cfg_path).ckpt_dir if cfg_path is not None else "checkpoints"
        ckpt_path = latest_ckpt(ckpt_dir)

    model, cfg, payload = load_model(ckpt_path, args.device)
    file_cfg = SLMConfig.load(cfg_path) if cfg_path is not None else None
    if file_cfg is not None:
        cfg.data_dir = file_cfg.data_dir
    if args.data:
        cfg.data_dir = args.data
    calib = file_cfg.calibration if file_cfg is not None else cfg.calibration
    steps = args.steps if args.steps is not None else calib.steps
    lr = args.lr if args.lr is not None else calib.lr
    delta = args.delta if args.delta is not None else calib.delta
    compile_model = args.compile if args.compile is not None else calib.compile
    batch_size = args.batch_size or calib.batch_size or cfg.batch_size
    if args.depths:
        depths = parse_depths(args.depths, cfg.max_loop)
    elif calib.depths:
        depths = parse_depths(",".join(str(d) for d in calib.depths), cfg.max_loop)
    else:
        depths = parse_depths(None, cfg.max_loop)

    tok, msk, offsets, meta = load_samples(cfg.data_dir)
    if meta["max_len"] != cfg.max_len or meta["align"] != cfg.align:
        raise ValueError(
            f"数据配置不匹配: 数据 max_len={meta['max_len']} align={meta['align']}，"
            f"配置 max_len={cfg.max_len} align={cfg.align}；请用同一配置重新预处理"
        )
    batcher = SampleBatcher(tok, msk, offsets, batch_size, cfg.max_batch_tokens, cfg.align, cfg.seed)
    print(
        f"[calibrate] ckpt={ckpt_path} step={payload.get('step')} "
        f"steps={steps} depths={depths} delta={delta} data={cfg.data_dir} "
        f"samples={meta['n_samples']} config={cfg_path if cfg_path is not None else 'ckpt 内置'}",
        flush=True,
    )
    metrics = calibrate(
        model,
        cfg,
        batcher,
        args.device,
        steps,
        lr,
        depths,
        delta,
        args.log_every,
        compile_model,
    )

    step = int(payload.get("step", 0))
    out = Path(args.out) if args.out else Path(cfg.ckpt_dir) / f"ckpt_{step:07d}_exitcal.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    calibrated = dict(payload)
    calibrated["model"] = model.state_dict()
    calibrated["config"] = cfg.to_dict()
    calibrated["exit_calibration"] = {"depths": depths, "delta": delta, "steps": steps, "lr": lr, **metrics}
    torch.save(calibrated, out)
    print(f"[calibrate] 已保存: {out}", flush=True)


if __name__ == "__main__":
    main()
