import time
import torch
from slm.chat import build_ids, decode, generate, load_model

model, cfg = load_model("checkpoints/ckpt_0042000_exitcal.pt", None, "cuda")
qs = ["苹果是什么水果？", "怎么才能早点睡着？", "饼干怎么做？", "你好，请介绍一下你自己。"]
for early in (True, False):
    print(f"=== early_exit={early} ===")
    for q in qs:
        out, st = generate(model, build_ids([("user", q)]), max_new=100, temperature=0.8, top_p=0.9,
                           early_exit=early)
        print(f"[{st['tok_per_s']:.1f} tok/s, 平均 loop {st['avg_loops']:.2f}] Q: {q}")
        print("A:", decode(out))
        print()
print(f"peak VRAM {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")