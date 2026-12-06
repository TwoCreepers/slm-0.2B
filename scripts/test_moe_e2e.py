"""端到端检查：SLM 训练步里 MoE 专家权重是否拿到梯度。"""
import torch

from slm.config import SLMConfig
from slm.model import SLM

cfg = SLMConfig()
cfg.d_model = 64
cfg.n_heads = 4
cfg.n_kv_heads = 2
cfg.rope_dim = 16
cfg.m_exp = 64
cfg.n_experts = 8
cfg.max_len = 64
cfg.max_loop = 2
cfg.attn_loop_group_boundaries = (1, 2)
cfg.mhc_loop_group_boundaries = (1, 2)
m = SLM(cfg).cuda()
tok = torch.randint(0, 259, (1, 64), device="cuda")
loss = m(tok, loop_steps=2).float().mean()
loss.backward()
for name in ("w_gate", "w_up", "w_down"):
    g = getattr(m.loop.moe, name).grad
    print(f"{name}: none={g is None} norm={g.norm().item() if g is not None else 0:.4f}")
print(f"gate.weight: none={m.loop.moe.gate.weight.grad is None}")
for i, mod in enumerate(m.loop.moe.shared_gates):
    print(f"shared_gates[{i}].weight: none={mod.weight.grad is None}")
