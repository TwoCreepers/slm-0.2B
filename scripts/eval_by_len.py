"""按 assistant 回答长度分桶算 held-out loss：看模型是真会答，还是只会背短模板。"""

import sys

import numpy as np
import torch
import torch.nn.functional as F

from slm.config import SLMConfig
from slm.data import load_samples
from slm.model import SLM

BUCKETS = [(0, 64), (64, 192), (192, 512), (512, 1024), (1024, 10**9)]


def main():
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "data"
    ckpt = sys.argv[2] if len(sys.argv) > 2 else "checkpoints/ckpt_0002000.pt"
    per_bucket = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    tok, msk, offsets, meta = load_samples(data_dir)
    lengths = np.diff(offsets)
    rng = np.random.default_rng(7)
    idx = rng.choice(len(lengths), size=min(20000, len(lengths)), replace=False)
    asst = np.array([int(msk[offsets[i] : offsets[i + 1]].sum()) for i in idx])
    print(f"抽样 {len(idx)} 条，assistant 字节数分位: p10={np.percentile(asst, 10):.0f} p50={np.percentile(asst, 50):.0f} p90={np.percentile(asst, 90):.0f} max={asst.max()}")

    cfg = SLMConfig.load("config/config.toml")
    model = SLM(cfg).cuda()
    model.load_state_dict(torch.load(ckpt, map_location="cuda", weights_only=False)["model"])
    model.eval()

    for lo, hi in BUCKETS:
        sel = [int(i) for i, a in zip(idx, asst) if lo <= a < hi and lengths[i] <= 2048]
        if len(sel) < 4:
            print(f"[{lo},{hi}) 样本不足（{len(sel)}），跳过")
            continue  # noqa: E501
        take = list(rng.choice(sel, size=min(per_bucket, len(sel)), replace=False))
        maxlen = (max(int(lengths[i]) for i in take) + 15) // 16 * 16
        T = torch.zeros((len(take), maxlen), dtype=torch.long)
        M = torch.zeros((len(take), maxlen), dtype=torch.float32)
        for r, i in enumerate(take):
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
        print(f"assistant [{lo},{hi}) 字节  n={len(take):2d}  loss mean {per.mean().item():.4f}  median {per.median().item():.4f}  max {per.max().item():.4f}")
        if hi >= 1024:
            j = int(per.argmax())
            i = take[j]
            s, e = int(offsets[i]), int(offsets[i + 1])
            print("  最长样本示例:", repr(bytes(tok[s:e].astype(np.uint8)).decode("utf-8", "replace")[:400]))


if __name__ == "__main__":
    main()