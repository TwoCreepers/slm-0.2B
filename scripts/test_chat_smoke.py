import time

import torch

from slm.chat import build_ids, decode, generate, load_model


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, cfg = load_model(None, "config/config.toml", dev)
    turns = [("user", "你好，请用一句话介绍你自己。")]
    out, st = generate(model, build_ids(turns), max_new=32, temperature=0.8, top_p=0.9, device=dev)
    print(f"第1轮 {st['tok_per_s']:.1f} tok/s 平均 loop {st['avg_loops']:.2f} -> {decode(out)!r}")
    turns += [("assistant", decode(out)), ("user", "能帮我写一段饼干的介绍吗？")]
    out2, st2 = generate(model, build_ids(turns), max_new=64, temperature=0.8, top_p=0.9, device=dev)
    print(f"第2轮 {st2['tok_per_s']:.1f} tok/s 平均 loop {st2['avg_loops']:.2f} -> {decode(out2)!r}")
    if dev == "cuda":
        print(f"峰值显存 {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    print("OK")


if __name__ == "__main__":
    main()