"""验证上采样/下采样分组 mask 的方向：每行恰有 1 个（上采样）或 factor 个（下采样）有效 key。"""

import torch

from slm.attention import group_mask, group_mask_expand
from slm.config import SLMConfig
from slm.model import SLM


def main():
    G, f = 16, 4
    up = group_mask_expand(G * f, G, f)
    assert up.shape == (G * f, G)
    assert torch.equal(up.sum(-1), torch.ones(G * f, dtype=up.dtype)), "上采样每行必须恰 1 个 key"
    # 相邻 f 个 query 共享同一个 key
    for i in range(0, G * f, f):
        for j in range(1, f):
            assert torch.equal(up[i], up[i + j])
    dn = group_mask(G, G * f, f)
    assert torch.equal(dn.sum(-1), torch.full((G,), float(f))), "下采样每行必须有 f 个 key"

    cfg = SLMConfig.load("config/config.toml")
    cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.n_down, cfg.down_factor = 64, 4, 2, 2, 4
    cfg.max_loop, cfg.mhc_n, cfg.swa_window, cfg.moe_topk = 4, 2, 32, 2
    cfg.rope_dim = 8  # 小测试：head_dim=16，旋转维度不超过 head_dim
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = SLM(cfg).to(dev).eval()
    tok = torch.randint(1, 256, (1, 128), device=dev)
    with torch.no_grad():
        logits = model(tok, loop_steps=2)
    flat = (logits.std(-1) < 1e-6).float().mean().item()
    print(f"logits {tuple(logits.shape)} 平坦位置占比 {flat:.4f}  per-pos std mean {logits.std(-1).mean().item():.4f}")
    assert flat < 0.05, "修复后 logits 不应有大面积平坦位置"
    print("OK")


if __name__ == "__main__":
    main()