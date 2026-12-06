import torch

from slm.config import SLMConfig
from slm.model import SLM

torch.manual_seed(0)
cfg = SLMConfig.load("config/config.toml")
dev = "cuda" if torch.cuda.is_available() else "cpu"
m = SLM(cfg).to(dev).eval()
tok = torch.randint(1, 256, (2, 256), device=dev)
with torch.no_grad():
    xf, f = m.encode_with_ctx(tok)
    z = m.loop(xf, steps=4)
    lg = m.decode(z, f)
    print("logits absmean", lg.abs().mean().item(), "absmax", lg.abs().max().item(), "std", lg.std().item(), "perpos std", lg.std(-1).mean().item())