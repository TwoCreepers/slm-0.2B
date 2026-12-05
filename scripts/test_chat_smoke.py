"""推理脚本冒烟测试：随机权重下验证多轮生成、计时与显存。"""

import time

import torch

from slm.chat import build_ids, decode, generate, load_model


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, cfg = load_model(None, "config/config.toml", dev)
    turns = [("user", "你好，请用一句话介绍你自己。")]
    t0 = time.time()
    out = generate(model, build_ids(turns), max_new=32, temperature=0.8, top_p=0.9, device=dev)
    dt = time.time() - t0
    text = decode(out)
    print(f"第1轮 {dt:.2f}s / {len(out)} tokens（{len(out) / max(dt, 1e-6):.1f} tok/s）-> {text!r}")
    turns += [("assistant", text), ("user", "能帮我写一段饼干的介绍吗？")]
    t0 = time.time()
    out2 = generate(model, build_ids(turns), max_new=64, temperature=0.8, top_p=0.9, device=dev)
    dt = time.time() - t0
    print(f"第2轮 {dt:.2f}s / {len(out2)} tokens（{len(out2) / max(dt, 1e-6):.1f} tok/s）-> {decode(out2)!r}")
    if dev == "cuda":
        print(f"峰值显存 {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    assert isinstance(out, list) and isinstance(out2, list)
    print("OK")


if __name__ == "__main__":
    main()