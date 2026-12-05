"""字节级语料预处理：jsonl(.xz) -> 变长样本（tokens/mask 扁平存储 + offsets.npy）。

每个 turn 编码为 [BOS] text [EOS]，并补齐 PAD 到 align（默认 16 = patch_size）的倍数，
保证 turn 边界永远落在 patch 边界上（训练与推理一致：推理时没有多余 token，只能 pad）。
每条对话最多一条样本；超出 max_len 时直接丢弃该 turn 及所有后续 turn，不再跨对话打包。

loss-mask 规则（标准 SFT，只在 assistant 上算 loss）：
  - assistant turn：text 字节 = 1，结尾 EOS = 1（学会停止），BOS = 0；
  - user turn：全部 = 0；
  - PAD（turn 补齐 / 批内补齐）= 0。

输出：
  tokens.bin   uint16 扁平拼接的 token
  loss_mask.bin uint8 同样长度的 mask
  offsets.npy  int64 [n_samples+1]，第 i 条样本是 tokens[offsets[i]:offsets[i+1]]
  meta.json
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
        mask[-1] = 1  # 结尾 EOS 算 loss（学会停止）
    return tokens, mask


def iter_dialog_samples(turns, align: int, max_len: int):
    """一条对话最多产出一条样本；放不下时丢弃该 turn 及所有后续 turn，不另开新样本。

    若放不下的是 assistant turn，则连带把它前面的 user turn 也丢弃（避免留下没有回复的提问）。
    yield (tokens, mask, padded, truncated, dropped_turns, dropped_tokens)。
    """
    chunks: list[tuple[str, np.ndarray, np.ndarray, int, int]] = []
    size = 0
    padded = 0
    truncated = 0
    dropped_turns = 0
    dropped_tokens = 0
    stopped = False

    for role, text in turns:
        toks, msk = encode_turn(role, text)
        pad = (-toks.size) % align
        if pad:
            toks = np.concatenate([toks, np.full(pad, PAD, dtype=np.uint16)])
            msk = np.concatenate([msk, np.zeros(pad, dtype=np.uint8)])
        trunc = 0
        if toks.size > max_len:
            trunc = int(toks.size - max_len)
            toks = toks[:max_len]
            msk = msk[:max_len]
        if stopped or (size and size + toks.size > max_len):
            if not stopped and role == "assistant" and chunks and chunks[-1][0] == "user":
                _, utoks, _, upad, utrunc = chunks.pop()
                size -= int(utoks.size)
                padded -= upad
                truncated -= utrunc
                dropped_turns += 1
                dropped_tokens += int(utoks.size)
            stopped = True
            dropped_turns += 1
            dropped_tokens += int(toks.size)
            continue
        chunks.append((role, toks, msk, pad, trunc))
        size += int(toks.size)
        padded += pad
        truncated += trunc
    if chunks:
        yield (
            np.concatenate([c[1] for c in chunks]),
            np.concatenate([c[2] for c in chunks]),
            padded,
            truncated,
            dropped_turns,
            dropped_tokens,
        )
    elif dropped_turns:
        yield np.empty(0, dtype=np.uint16), np.empty(0, dtype=np.uint8), 0, 0, dropped_turns, dropped_tokens


def preprocess(input_dir, output_dir, max_len: int = 8192, align: int = 16) -> dict:
    assert align > 0 and align % PATCH_SIZE == 0, f"align 必须是 {PATCH_SIZE} 的倍数"
    assert max_len % align == 0, f"max_len 必须是 align={align} 的倍数"
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(p for p in input_dir.iterdir() if p.suffix == ".jsonl" or p.name.endswith(".jsonl.xz"))
    if not files:
        raise FileNotFoundError(f"{input_dir} 下没有 .jsonl / .jsonl.xz")

    out_tok = output_dir / "tokens.bin"
    out_msk = output_dir / "loss_mask.bin"
    out_off = output_dir / "offsets.npy"
    n_dialogs = n_turns = n_samples = n_tokens = n_assistant = 0
    padded_tokens = truncated_tokens = dropped_turns = dropped_tokens = 0
    assistant_first = 0
    offsets: list[int] = [0]

    with open(out_tok, "wb") as ft, open(out_msk, "wb") as fm:
        for fp in files:
            for turns in iter_dialog_turns(fp):
                n_dialogs += 1
                n_turns += len(turns)
                if turns[0][0] == "assistant":
                    assistant_first += 1
                for toks, msk, padded, truncated, drop_t, drop_tok in iter_dialog_samples(turns, align, max_len):
                    if toks.size:
                        ft.write(toks.tobytes())
                        fm.write(msk.tobytes())
                        offsets.append(offsets[-1] + int(toks.size))
                        n_samples += 1
                        n_tokens += int(toks.size)
                        n_assistant += int(msk.sum())
                    padded_tokens += padded
                    truncated_tokens += truncated
                    dropped_turns += drop_t
                    dropped_tokens += drop_tok

    np.save(out_off, np.asarray(offsets, dtype=np.int64))
    meta = {
        "layout": "samples",
        "n_samples": n_samples,
        "n_tokens": n_tokens,
        "max_len": max_len,
        "align": align,
        "patch_size": PATCH_SIZE,
        "vocab_size": VOCAB_SIZE,
        "bos": BOS,
        "eos": EOS,
        "pad": PAD,
        "tok_dtype": "uint16",
        "mask_dtype": "uint8",
        "loss_mask_rule": "assistant text bytes + assistant EOS = 1; user/BOS/PAD = 0",
        "n_dialogs": n_dialogs,
        "n_turns": n_turns,
        "n_assistant_tokens": n_assistant,
        "assistant_ratio": round(n_assistant / n_tokens, 4) if n_tokens else 0.0,
        "padded_tokens": padded_tokens,
        "truncated_tokens": truncated_tokens,
        "dropped_turns": dropped_turns,
        "dropped_tokens": dropped_tokens,
        "assistant_first": assistant_first,
        "files": [p.name for p in files],
    }
    (output_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def load_samples(output_dir):
    """读取扁平样本，返回 (tokens memmap, mask memmap, offsets, meta)。"""
    output_dir = Path(output_dir)
    meta = json.loads((output_dir / "meta.json").read_text(encoding="utf-8"))
    if meta.get("layout") != "samples":
        raise ValueError(f"{output_dir} 是旧的打包格式，请用 python -m slm.data 重新预处理")
    offsets = np.load(output_dir / "offsets.npy")
    n_tokens = int(offsets[-1])
    tok = np.memmap(str(output_dir / "tokens.bin"), dtype=np.uint16, mode="r", shape=(n_tokens,))
    msk = np.memmap(str(output_dir / "loss_mask.bin"), dtype=np.uint8, mode="r", shape=(n_tokens,))
    return tok, msk, offsets, meta


class SampleBatcher:
    """按长度分组 + token 预算构造变长 batch（批次内右补 PAD 到 align 的倍数）。"""

    def __init__(self, tok, msk, offsets, batch_size=1, max_tokens=8192, align=16, seed=0):
        self.tok = tok
        self.msk = msk
        self.offsets = offsets
        self.lengths = np.diff(offsets).astype(np.int64)
        self.batch_size = max(1, batch_size)
        self.max_tokens = max(0, max_tokens)
        self.align = max(1, align)
        self.rng = np.random.default_rng(seed)
        self._it = None
        if len(self.lengths) == 0:
            raise ValueError("数据集为空")

    def _epoch(self):
        n = len(self.lengths)
        order = self.rng.permutation(n)
        batch: list[int] = []
        used = 0
        max_len = 0
        for start in range(0, n, 4096):
            part = order[start : start + 4096]
            part = part[np.argsort(self.lengths[part], kind="stable")]  # 长度接近的样本放一起，减少 padding
            for i in part:
                length = int(self.lengths[int(i)])
                # 预算按 collate 后的 B*L 控制（短样本会被 pad 到批内最长样本），
                # 否则「1 条长样本 + 大量短样本」的总长不超预算，padding 却会放大几十倍。
                new_max = length if length > max_len else max_len
                projected = (len(batch) + 1) * new_max
                if batch and (len(batch) >= self.batch_size or (self.max_tokens and projected > self.max_tokens)):
                    yield batch
                    batch, used, max_len = [], 0, 0
                    new_max = length
                batch.append(int(i))
                used += length
                max_len = new_max
        if batch:
            yield batch

    def next_batch(self) -> list[int]:
        if self._it is None:
            self._it = self._epoch()
        try:
            return next(self._it)
        except StopIteration:
            self._it = self._epoch()
            return next(self._it)

    def collate(self, indices: list[int]) -> tuple[np.ndarray, np.ndarray]:
        lengths = [int(self.lengths[i]) for i in indices]
        max_len = max(lengths)
        max_len = (max_len + self.align - 1) // self.align * self.align
        tok = np.full((len(indices), max_len), PAD, dtype=np.uint16)
        msk = np.zeros((len(indices), max_len), dtype=np.uint8)
        for row, i in enumerate(indices):
            start = int(self.offsets[i])
            end = int(self.offsets[i + 1])
            n = end - start
            tok[row, :n] = self.tok[start:end]
            msk[row, :n] = self.msk[start:end]
        return tok, msk


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", default=None, help="默认取配置 [data].data_dir")
    ap.add_argument("--config", default=None, help="配置文件；读取 max_len / align / data_dir")
    ap.add_argument("--max-len", type=int, default=None)
    ap.add_argument("--align", type=int, default=None)
    args = ap.parse_args()

    from .config import SLMConfig

    cfg = SLMConfig.load(args.config) if args.config else None
    output = args.output or (cfg.data_dir if cfg else "data")
    max_len = args.max_len or (cfg.max_len if cfg else 8192)
    align = args.align if args.align is not None else (cfg.align if cfg else 16)
    meta = preprocess(args.input, output, max_len, align)
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
