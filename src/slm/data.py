"""字节级语料预处理：jsonl(.xz) -> 定长 uint16 bin（训练时 mmap 读取）。

词表：256 字节 + 3 特殊 token（BOS=256, EOS=257, PAD=258），共 259。
每个 jsonl 行 = 一个多轮对话 {id, turns:[{role,text}]}。
对话转序列：[BOS] text_utf8 [EOS] [BOS] text_utf8 [EOS] ...
流式：逐 token 填入 max_len 块（默认 8192 = 16 的倍数，patch 对齐），
块满即写盘；最后不足一块填 PAD。输出 train.bin（uint16 [N, max_len]）+ meta.json。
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


def iter_dialog_texts(path: Path):
    """逐行 yield 一个对话的文本列表。"""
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
            texts = [t["text"] for t in turns if t.get("text")]
            if texts:
                yield texts


def encode_text(text: str) -> np.ndarray:
    """一段文本 -> [BOS] + utf8 字节 + [EOS]，uint16 数组。"""
    raw = text.encode("utf-8")
    chunk = np.empty(len(raw) + 2, dtype=np.uint16)
    chunk[0] = BOS
    if len(raw):
        chunk[1:-1] = np.frombuffer(raw, dtype=np.uint8)
    chunk[-1] = EOS
    return chunk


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

    out_path = output_dir / "train.bin"
    n_tokens = n_dialogs = n_turns = n_blocks = 0

    block = np.empty(max_len, dtype=np.uint16)
    pos = 0

    with open(out_path, "wb") as fout:
        def emit_full():
            nonlocal pos, n_blocks
            fout.write(block.tobytes())
            n_blocks += 1
            pos = 0

        for fp in files:
            for texts in iter_dialog_texts(fp):
                n_dialogs += 1
                n_turns += len(texts)
                for text in texts:
                    chunk = encode_text(text)
                    n_tokens += int(chunk.size)
                    c = 0
                    while c < chunk.size:
                        take = min(max_len - pos, chunk.size - c)
                        block[pos:pos + take] = chunk[c:c + take]
                        pos += take
                        c += take
                        if pos == max_len:
                            emit_full()

        padded_tokens = 0
        if pos > 0:
            padded_tokens = max_len - pos
            block[pos:] = PAD
            emit_full()

    meta = {
        "n_blocks": n_blocks,
        "max_len": max_len,
        "patch_size": PATCH_SIZE,
        "vocab_size": VOCAB_SIZE,
        "bos": BOS, "eos": EOS, "pad": PAD,
        "dtype": "uint16",
        "n_dialogs": n_dialogs,
        "n_turns": n_turns,
        "n_tokens": n_tokens,
        "padded_tokens": padded_tokens,
        "bytes_on_disk": n_blocks * max_len * 2,
        "files": [p.name for p in files],
    }
    (output_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return meta


def load_blocks(output_dir):
    """mmap 读取 train.bin，返回 (memmap, meta)。"""
    meta = json.loads((Path(output_dir) / "meta.json").read_text(encoding="utf-8"))
    mm = np.memmap(
        str(Path(output_dir) / "train.bin"),
        dtype=np.uint16, mode="r", shape=(meta["n_blocks"], meta["max_len"]),
    )
    return mm, meta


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
