from slm.chat import build_ids, decode, generate, load_model

model, cfg = load_model("checkpoints/ckpt_0026000.pt", None, "cuda")
qs = ["苹果是什么水果？", "怎么才能早点睡着？", "饼干怎么做？", "你好，请介绍一下你自己。"]
for q in qs:
    out = generate(model, build_ids([("user", q)]), max_new=160, temperature=0.8, top_p=0.9)
    print("Q:", q)
    print("A:", decode(out))
    print()