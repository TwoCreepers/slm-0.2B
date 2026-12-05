import torch
from slm.chat import build_ids, load_model
from slm.data import PAD, BOS, EOS, PATCH_SIZE

model, cfg = load_model("checkpoints/ckpt_0007000.pt", None, "cuda")
ids = build_ids([("user", "你好，请用一句话介绍你自己。")])
print("prompt len", len(ids), "head", ids[:4], "tail", ids[-8:])
cur = list(ids)
outs = []
for i in range(24):
    L = len(cur)
    padded = cur + [PAD] * ((-L) % PATCH_SIZE)
    x = torch.tensor([padded], device="cuda")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(x, loop_steps=None)
    tok = int(logits[0, L - 1].argmax())
    outs.append(tok)
    cur.append(tok)
print("tokens", outs)
print("decoded", repr(bytes([t for t in outs if t < 256]).decode("utf-8", "replace")))
# 用训练集里真实样本验证：取一条样本，前半段做 prompt，看预测
import numpy as np
from slm.data import load_samples
tok, msk, offsets, meta = load_samples("data")
s, e = int(offsets[0]), int(offsets[1])
sample = tok[s:e].astype(np.int64)
cut = 64
x = torch.tensor([sample[:cut].tolist() + [PAD] * ((-cut) % PATCH_SIZE)], device="cuda")
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    lg = model(x)
pred = lg[0, cut - 1].argmax().item()
print("train sample: pred next", pred, "actual", sample[cut], "match", pred == sample[cut])
print("sample head", repr(bytes(sample[:60].astype(np.uint8)).decode("utf-8", "replace")))