"""自动化流水线：深度调度训练（冻结 exit 头）→ exit 头校准，一条命令跑完两步。"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

from .config import SLMConfig

_CKPT_RE = re.compile(r"ckpt_\d+")


def latest_ckpt(ckpt_dir: str | Path) -> Path:
    ckpts = sorted(p for p in Path(ckpt_dir).glob("ckpt_*.pt") if _CKPT_RE.fullmatch(p.stem))
    if not ckpts:
        raise FileNotFoundError(f"{ckpt_dir} 下没有 ckpt_*.pt")
    return ckpts[-1]


def _run(cmd: list[str]) -> int:
    print("[pipeline] $ " + " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd)
    try:
        return proc.wait()
    except KeyboardInterrupt:
        print("[pipeline] 收到 Ctrl+C，等待子进程保存检查点并退出……", flush=True)
        proc.wait()
        return 130


def main() -> int:
    ap = argparse.ArgumentParser(description="训练（深度调度）→ exit 头校准，自动跑完两步")
    ap.add_argument("--config", default=None, help="配置文件；默认 config/config.toml")
    ap.add_argument("--max-steps", type=int, default=None, help="覆盖训练步数")
    ap.add_argument("--data", default=None, help="覆盖 data_dir")
    ap.add_argument("--compile", action="store_true", help="训练时编译单次 loop block")
    ap.add_argument("--ckpt", default=None, help="已有 ckpt：跳过训练，直接校准该文件")
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--skip-calib", action="store_true")
    ap.add_argument("--calib-steps", type=int, default=300)
    ap.add_argument("--calib-lr", type=float, default=1e-3)
    ap.add_argument("--calib-delta", type=float, default=0.1)
    ap.add_argument("--depths", default=None, help="校准 decode 深度，如 2,4,8,16")
    ap.add_argument("--out", default=None, help="校准后 ckpt 输出路径")
    args = ap.parse_args()

    cfg_path = Path(args.config) if args.config else Path("config/config.toml")
    cfg = SLMConfig.load(cfg_path) if cfg_path.is_file() else SLMConfig()
    ckpt = Path(args.ckpt) if args.ckpt else None

    if not args.skip_train and ckpt is None:
        cmd = [sys.executable, "-m", "slm.train"]
        if cfg_path.is_file():
            cmd += ["--config", str(cfg_path)]
        if args.data:
            cmd += ["--data", args.data]
        if args.max_steps:
            cmd += ["--max-steps", str(args.max_steps)]
        if args.compile:
            cmd.append("--compile")
        rc = _run(cmd)
        if rc == 130:
            print("[pipeline] 训练被中断，跳过校准。", flush=True)
            return 130
        if rc != 0:
            print(f"[pipeline] 训练失败（exit {rc}），停止。", flush=True)
            return rc
        ckpt = latest_ckpt(cfg.ckpt_dir)
        print(f"[pipeline] 使用训练检查点: {ckpt}", flush=True)

    if args.skip_calib:
        print("[pipeline] 已跳过校准（--skip-calib）。", flush=True)
        return 0

    if ckpt is None:
        ckpt = latest_ckpt(cfg.ckpt_dir)
    cmd = [
        sys.executable,
        "-m",
        "slm.calibrate_exit",
        "--ckpt",
        str(ckpt),
        "--steps",
        str(args.calib_steps),
        "--lr",
        str(args.calib_lr),
        "--delta",
        str(args.calib_delta),
    ]
    if args.data:
        cmd += ["--data", args.data]
    if args.depths:
        cmd += ["--depths", args.depths]
    if args.out:
        cmd += ["--out", args.out]
    rc = _run(cmd)
    if rc != 0:
        print(f"[pipeline] 校准失败（exit {rc}）。", flush=True)
        return rc

    outs = sorted(Path(cfg.ckpt_dir).glob("ckpt_*_exitcal.pt"))
    if outs:
        print(f"[pipeline] 全部完成，校准后检查点: {outs[-1]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
