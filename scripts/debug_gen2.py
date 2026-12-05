import numpy as np
import torch
import torch.nn.functional as F
from slm.chat import load_model
from slm.data import PAD, load_samples

model, cfg = load_model("checkpoints/ckpt_0007000.pt", None, "cuda")
tok, msk, offsets, meta = load_samples("data")
for k in range(3):
    s, e = int(offsets[k]), int(offsets[k + 1])
    sample = tok[s:e].astype(np.int64)
    m = msk[s:e].astype(np.int64)
    first = int(np.argmax(m > 0))
    cut = first
    x = torch.tensor([sample[:cut].tolist() + [PAD] * ((-cut) % 16)], device="cuda")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        lg = model(x)
    prev = lg[0, cut - 1].float()
    top = prev.topk(5)
    print(f"sample{k}: assistant first byte at {first} (mod16={first % 16}), prev token {sample[first - 1]}")
    print("  top5", top.indices.tolist(), [round(v, 2) for v in top.values.tolist()], "actual", int(sample[cut]))
    print("  head", repr(bytes(sample[:40].astype(np.uint8)).decode("utf-8", "replace")))
    # 在 assistant 内部再取一个点
    mid = first + 20
    x2 = torch.tensor([sample[:mid].tolist() + [PAD] * ((-mid) % 16)], device="cuda")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        lg2 = model(x2)
    top2 = lg2[0, mid - 1].float().topk(5)
    print("  mid top5", top2.indices.tolist(), "actual", int(sample[mid]))