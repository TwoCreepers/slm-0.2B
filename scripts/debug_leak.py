import numpy as np
import torch
import torch.nn.functional as F

from slm.chat import load_model
from slm.data import PAD, load_samples

model, cfg = load_model("checkpoints/ckpt_0007000.pt", None, "cuda")
tok, msk, offsets, meta = load_samples("data")
s, e = int(offsets[0]), int(offsets[1])
sample = tok[s:e].astype(np.int64)
m = msk[s:e].astype(np.int64)
first = int(np.argmax(m > 0))
print("len", len(sample), "assistant first", first)
for off in (5, 9, 13, 17):
    i = first + off
    cut = i
    x1 = torch.tensor([sample[:cut].tolist() + [PAD] * ((-cut) % 16)], device="cuda")
    x2 = torch.tensor([sample.tolist() + [PAD] * ((-len(sample)) % 16)], device="cuda")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        l1 = model(x1)[0, cut - 1].float()
        l2 = model(x2)[0, cut - 1].float()
    p1 = F.softmax(l1, -1)
    p2 = F.softmax(l2, -1)
    ce1 = -torch.log(p1[sample[cut]]).item()
    ce2 = -torch.log(p2[sample[cut]]).item()
    print("pos", i, "mod16", i % 16, "cutoff CE", round(ce1, 3), "full CE", round(ce2, 3), "actual", int(sample[cut]))