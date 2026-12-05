"""字节级语料预处理：jsonl(.xz) -> 定长 uint16 token bin + uint8 loss-mask bin（mmap 读取）。

词表：256 字节 + 3 特殊 token（BOS=256, EOS=257, PAD=258），共 259。
每个 jsonl 行 = 一个多轮对话 {id, turns:[{role,text}]}。
每个 turn 编码：[BOS] text_utf8 [EOS]。

loss-mask 规则（标准 SFT，只在 assistant 上算 loss）：
  - assistant turn：text 字节 = 1，结尾 EOS = 1（学会停止），BOS = 0；
  - user turn：全部 = 0；
  - PAD = 0。

流式：逐 token 填入 max_len 块（默认 8192 = 16 的倍数，patch 对齐），块满即写盘；
最后不足一块 token 填 PAD、mask 填 0。
输出 train.bin（uint16 [N, max_len]）+ loss_mask.bin（uint8 [N, max_len]）+ meta.json。
"""
from __future__ import annotations

import argparse
import json
import lzma
from pathlib import Path

import numpy as np

BOS = 256
EOS = 257
PAD = 258
VOCAB_SIZE = 259
PATCH_SIZE = 16  # 2 次 4x 下采样


def iter_dialog_turns(path: Path):
    """逐行 yield 一个对话的 (role, text) 列表。"""
    opener = lzma.open if path.suffix == ".xz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            turns = obj.get("turns") or []
            out = [(t.get("role"), t["text"]) for t in turns if t.get("text")]
            if out:
                yield out


def encode_turn(role: str, text: str) -> tuple[np.ndarray, np.ndarray]:
    """一个 turn -> (tokens uint16, mask uint8)。mask 见模块 docstring。"""
    raw = text.encode("utf-8")
    n = len(raw)
    tokens = np.empty(n + 2, dtype=np.uint16)
    mask = np.zeros(n + 2, dtype=np.uint8)
    tokens[0] = BOS
    if n:
        tokens[1:-1] = np.frombuffer(raw, dtype=np.uint8)
    tokens[-1] = EOS
    if role == "assistant":
        mask[1:-1] = 1  # text 字节算 loss
        mask[-1] = 1    # 结尾 EOS 算 loss（学会停止）
    return tokens, mask


def preprocess(input_dir, output_dir, max_len: int = 8192) -> dict:
    assert max_len % PATCH_SIZE == 0, f"max_len 必须能被 patch_size={PATCH_SIZE} 整除"
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(
        p for p in input_dir.iterdir()
        if p.suffix == ".jsonl" or p.name.endswith(".jsonl.xz")
    )
    if not files:
        raise FileNotFoundError(f"{input_dir} 下没有 .jsonl / .jsonl.xz")

    out_tok = output_dir / "train.bin"
    out_msk = output_dir / "loss_mask.bin"
    n_tokens = n_assistant = n_dialogs = n_turns = n_blocks = 0

    tok_block = np.empty(max_len, dtype=np.uint16)
    msk_block = np.zeros(max_len, dtype=np.uint8)
    pos = 0

    with open(out_tok, "wb") as ft, open(out_msk, "wb") as fm:
        def emit_full():
            nonlocal pos, n_blocks
            ft.write(tok_block.tobytes())
            fm.write(msk_block.tobytes())
            n_blocks += 1
            pos = 0

        for fp in files:
            for turns in iter_dialog_turns(fp):
                n_dialogs += 1
                n_turns += len(turns)
                for role, text in turns:
                    toks, msk = encode_turn(role, text)
                    n_tokens += int(toks.size)
                    n_assistant += int(msk.sum())
                    c = 0
                    while c < toks.size:
                        take = min(max_len - pos, toks.size - c)
                        tok_block[pos:pos + take] = toks[c:c + take]
                        msk_block[pos:pos + take] = msk[c:c + take]
                        pos += take
                        c += take
                        if pos == max_len:
                            emit_full()

        padded_tokens = 0
        if pos > 0:
            padded_tokens = max_len - pos
            tok_block[pos:] = PAD
            msk_block[pos:] = 0  # PAD 不算 loss
            emit_full()

    meta = {
        "n_blocks": n_blocks,
        "max_len": max_len,
        "patch_size": PATCH_SIZE,
        "vocab_size": VOCAB_SIZE,
        "bos": BOS, "eos": EOS, "pad": PAD,
        "tok_dtype": "uint16", "mask_dtype": "uint8",
        "loss_mask_rule": "assistant text bytes + assistant EOS = 1; user/BOS/PAD = 0",
        "n_dialogs": n_dialogs,
        "n_turns": n_turns,
        "n_tokens": n_tokens,
        "n_assistant_tokens": n_assistant,
        "assistant_ratio": round(n_assistant / n_tokens, 4) if n_tokens else 0.0,
        "padded_tokens": padded_tokens,
        "tok_bytes": n_blocks * max_len * 2,
        "mask_bytes": n_blocks * max_len,
        "files": [p.name for p in files],
    }
    (output_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return meta


def load_blocks(output_dir):
    """mmap 读取，返回 (tokens memmap, mask memmap, meta)。"""
    meta = json.loads((Path(output_dir) / "meta.json").read_text(encoding="utf-8"))
    shape = (meta["n_blocks"], meta["max_len"])
    tok = np.memmap(str(Path(output_dir) / "train.bin"), dtype=np.uint16, mode="r", shape=shape)
    msk = np.memmap(str(Path(output_dir) / "loss_mask.bin"), dtype=np.uint8, mode="r", shape=shape)
    return tok, msk, meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", default="data")
    ap.add_argument("--max-len", type=int, default=8192)
    args = ap.parse_args()
    meta = preprocess(args.input, args.output, args.max_len)
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
