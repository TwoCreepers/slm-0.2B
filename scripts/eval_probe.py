"""评估探针：抽样算 held-out loss、数据重复率与字节熵，判断 0.15 的 loss 是不是数据本身太容易。"""

import hashlib
import math
import sys

import numpy as np
import torch
import torch.nn.functional as F

from slm.config import SLMConfig
from slm.data import load_samples
from slm.model import SLM


def main():
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "data"
    ckpt = sys.argv[2] if len(sys.argv) > 2 else "checkpoints/ckpt_0002000.pt"
    tok, msk, offsets, meta = load_samples(data_dir)
    lengths = np.diff(offsets)
    n = len(lengths)
    rng = np.random.default_rng(123)
    idx = rng.choice(n, size=min(4096, n), replace=False)

    seen = {}
    for i in idx:
        h = hashlib.md5(tok[offsets[i] : offsets[i + 1]].tobytes()).hexdigest()
        seen.setdefault(h, []).append(int(i))
    dups = sum(len(v) - 1 for v in seen.values() if len(v) > 1)
    print(f"抽样 {len(idx)} 条：唯一 {len(seen)}，重复副本 {dups}（{dups / len(idx):.2%}）")

    sub = tok[rng.choice(len(tok), 200_000, replace=False)].astype(np.int64)
    counts = np.bincount(sub, minlength=259).astype(np.float64)
    p = counts / counts.sum()
    h = -float(np.sum(p[p > 0] * np.log(p[p > 0])))
    print(f"全局 unigram 熵 {h:.3f} nats（{h / math.log(2):.2f} bits/byte）—— 这是不看上下文的预测下界")

    cfg = SLMConfig.load("config/config.toml")
    model = SLM(cfg).cuda()
    model.load_state_dict(torch.load(ckpt, map_location="cuda", weights_only=False)["model"])
    model.eval()

    cand = [int(i) for i in idx if 48 <= lengths[i] <= 2048]
    tgt = list(rng.choice(cand, size=min(32, len(cand)), replace=False))
    maxlen = (max(int(lengths[i]) for i in tgt) + 15) // 16 * 16
    T = torch.zeros((len(tgt), maxlen), dtype=torch.long)
    M = torch.zeros((len(tgt), maxlen), dtype=torch.float32)
    for r, i in enumerate(tgt):
        s, e = int(offsets[i]), int(offsets[i + 1])
        T[r, : e - s] = torch.from_numpy(tok[s:e].astype(np.int64))
        M[r, : e - s] = torch.from_numpy(msk[s:e].astype(np.float32))
    T, M = T.cuda(), M.cuda()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(T, loop_steps=8)
        ce = F.cross_entropy(logits[:, :-1].float().reshape(-1, cfg.vocab_size), T[:, 1:].reshape(-1), reduction="none")
        ce = ce.view(T.shape[0], -1)
        lm = M[:, 1:]
        per = (ce * lm).sum(1) / lm.sum(1).clamp(min=1)
    print(f"held-out loss: mean {per.mean().item():.4f}  median {per.median().item():.4f}  min {per.min().item():.4f}  max {per.max().item():.4f}")

    order = per.argsort()
    for j in [int(order[0]), int(order[-1])]:
        i = tgt[j]
        s, e = int(offsets[i]), int(offsets[i + 1])
        txt = bytes(tok[s:e].astype(np.uint8)).decode("utf-8", "replace")
        print(f"--- loss={per[j].item():.4f} len={e - s}")
        print(repr(txt[:300]))


if __name__ == "__main__":
    main()