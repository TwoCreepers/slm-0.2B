"""对话/推理：加载检查点，按训练格式构造多轮对话（BOS + text + EOS，turn 对齐 16）并逐字节生成。"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from .config import SLMConfig
from .data import BOS, EOS, PAD, PATCH_SIZE, encode_turn
from .model import SLM


def build_ids(turns: list[tuple[str, str]], open_assistant: bool = True) -> list[int]:
    """把多轮对话编码成训练时的 token 序列（每个 turn 右补 PAD 到 patch 对齐）。

    open_assistant=True 时在末尾追加 assistant turn 的 BOS：训练时 assistant 内容的
    前一个 token 就是 BOS（BOS 本身不算 loss），推理必须保持一致，否则模型要在 PAD 上
    凭空预测 BOS——而 PAD 位置没有监督，预测是随机的。
    """
    ids: list[int] = []
    for role, text in turns:
        toks, _ = encode_turn(role, text)
        ids.extend(int(v) for v in toks)
        ids.extend([PAD] * ((-int(toks.size)) % PATCH_SIZE))
    if open_assistant:
        ids.append(BOS)
    return ids


def decode(ids: list[int]) -> str:
    return bytes(v for v in ids if 0 <= v < 256).decode("utf-8", "replace")


def sample_token(logits: torch.Tensor, temperature: float = 0.8, top_p: float = 0.9, top_k: int = 0) -> int:
    if temperature <= 0:
        return int(logits.argmax())
    logits = logits.float() / temperature
    if top_k:
        k = min(top_k, logits.numel())
        kth = torch.topk(logits, k).values[-1]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    probs = F.softmax(logits, dim=-1)
    if top_p < 1.0:
        sorted_p, order = torch.sort(probs, descending=True)
        cum = torch.cumsum(sorted_p, dim=0)
        sorted_p = sorted_p.masked_fill((cum - sorted_p) >= top_p, 0.0)
        probs = torch.zeros_like(probs).scatter(0, order, sorted_p)
        probs = probs / probs.sum().clamp_min(1e-12)
    return int(torch.multinomial(probs, 1))


@torch.no_grad()
def generate(
    model: SLM,
    ids: list[int],
    max_new: int = 256,
    temperature: float = 0.8,
    top_p: float = 0.9,
    top_k: int = 0,
    loop_steps: int | None = None,
    device: str = "cuda",
) -> list[int]:
    start = len(ids)
    out = list(ids)
    for _ in range(max_new):
        length = len(out)
        padded = out + [PAD] * ((-length) % PATCH_SIZE)
        x = torch.tensor([padded], dtype=torch.long, device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(device).startswith("cuda")):
            logits = model(x, loop_steps=loop_steps)
        nxt = sample_token(logits[0, length - 1], temperature, top_p, top_k)
        if nxt == EOS:
            break
        if nxt in (BOS, PAD):
            continue
        out.append(nxt)
    return out[start:]


def load_model(ckpt_path: str | None, config_path: str | None, device: str) -> tuple[SLM, SLMConfig]:
    if ckpt_path:
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = SLMConfig.from_dict(payload["config"])
    else:
        cfg = SLMConfig.load(config_path or "config/config.toml")
        payload = None
    model = SLM(cfg).to(device)
    if payload is not None:
        model.load_state_dict(payload["model"])
        print(f"已加载 {ckpt_path}（step {payload.get('step', '?')}）")
    else:
        print("[warn] 未提供 --ckpt，使用随机初始化权重（只用于验证脚本流程）")
    model.eval()
    return model, cfg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--prompt", default=None, help="单轮提问；不给则进入交互模式")
    ap.add_argument("--system", default=None, help="可选的 system prompt，作为第一个 user turn 发送")
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--loop-steps", type=int, default=None, help="推理循环步数，默认用配置的 max_loop")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    model, cfg = load_model(args.ckpt, args.config, args.device)
    turns: list[tuple[str, str]] = []
    if args.system:
        turns.append(("user", args.system))
        turns.append(("assistant", "好的。"))

    def reply(text: str) -> str:
        turns.append(("user", text))
        new_ids = generate(
            model,
            build_ids(turns),
            max_new=args.max_new,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            loop_steps=args.loop_steps,
            device=args.device,
        )
        answer = decode(new_ids)
        turns.append(("assistant", answer))
        return answer

    if args.prompt:
        print(reply(args.prompt))
        return

    print("交互模式：直接输入问题，Ctrl-C 退出。")
    while True:
        try:
            text = input("\n你> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            continue
        answer = reply(text)
        print(f"模型> {answer}")


if __name__ == "__main__":
    main()
