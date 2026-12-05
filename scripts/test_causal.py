"""因果性测试：截断输入与完整输入在同一位置的 logits 必须一致（无未来信息泄漏）。"""

import torch

from slm.config import SLMConfig
from slm.model import SLM


def main():
    torch.manual_seed(0)
    cfg = SLMConfig.load("config/config.toml")
    cfg.d_model, cfg.n_heads, cfg.n_kv_heads = 64, 4, 2
    cfg.n_down, cfg.down_factor, cfg.swa_window = 2, 4, 32
    cfg.max_loop, cfg.mhc_n, cfg.moe_topk, cfg.rope_dim = 4, 2, 2, 8
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = SLM(cfg).to(dev).eval()
    tokens = torch.randint(1, 256, (1, 64), device=dev)
    with torch.no_grad():
        full = model(tokens)
        for cut in (16, 32, 48):
            short = model(tokens[:, :cut])
            a = full[0, cut - 1]
            b = short[0, cut - 1]
            diff = (a - b).abs().max().item()
            print(f"cut={cut}: |full - truncated| max = {diff:.3e}")
            assert diff < 1e-4, f"位置 {cut - 1} 仍有未来信息泄漏"
    print("OK：解码链路严格因果")


if __name__ == "__main__":
    main()