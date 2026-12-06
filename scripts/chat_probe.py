from slm.chat import build_ids, decode, generate, load_model

model, cfg = load_model("checkpoints/ckpt_0042000_exitcal.pt", None, "cuda")
qs = ["苹果是什么水果？", "怎么才能早点睡着？", "饼干怎么做？", "你好，请介绍一下你自己。"]
for q in qs:
    out, st = generate(model, build_ids([("user", q)]), max_new=160, temperature=0.8, top_p=0.9)
    print(f"Q: {q}")
    print(f"A: {decode(out)}")
    print(f"   [{st['tok_per_s']:.1f} tok/s | 平均 loop {st['avg_loops']:.2f}]")
    print()