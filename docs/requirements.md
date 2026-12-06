# SLM 需求规格（草案 v0.4）

> 字节级 + patch 分层 + Loop Transformer + MoE + softmax-free 注意力 的 SLM。
> 标记：`✅ 已确定`；`💡 建议`（可改）；`❓ 待拍板`。

---

## 0. 定位与目标

- 类型：**字节级自回归 LM**，词表 = 256 字节 + 少量特殊 token。
- ✅ **目标参数 ~0.2B**（约 206M，MoE 占 ~190M，见 §8）。
- ✅ **最大上下文 8192 byte**。
- 结构：前端编码器（因果滑窗 + 两级 4x 下采样）→ 主层（Loop Transformer，patch 级因果）→ 后端解码器（两级 4x 上采样 + 因果滑窗）→ 分类头。
- 血缘参照：MegaByte / BLT（字节+patch 分层）、Loop Transformers（循环深度）、DeepSeek-V3/V4（MoE 偏置负载均衡、sqrtsoftplus 门控、mHC、Muon）、Sigmoid/Gated attention（softmax-free）、GQA。

## 1. 术语约定

| 术语 | 含义 |
|---|---|
| byte | 输入最小单位，0–255 |
| patch | 两次 4x 下采样后，主层 1 token 对应 **16 连续 byte** |
| 滑窗 attention | 因果 window=8（self + 前 7） |
| 下采样 attention | 4 token → 1 token（`Wq=Linear(4·640,640)`） |
| 上采样 attention | 1 token → 4 token（`Linear(640,4·640)`） |
| 主层 / Loop | 单 block 循环执行，max 16、min 1 |
| mHC | Manifold-Constrained Hyper-Connections（DeepSeek arXiv:2512.24880 / DeepSeek-V4 §2.2），n 条并行残差流（n 可配，先 2） |
| 循环分组解耦 | 注意力投影 / mHC 权重按循环步分组，组内共享、组间独立；两者分组**各自独立配置** |
| MoE | 128 独立专家 + 1 共享专家 |
| Muon | 矩阵参数优化器（Newton-Schulz 正交化动量，DS V3.1/V3.2） |
| sqrtsoftplus | `√(log(1+eˣ))`，MoE 路由门控（抄 DSV4） |

## 2. 总体数据流（前向）

```text
bytes [L, L<=8192]
  -> Embed(640)
  -> + RoPE(64, base_front) -> 因果 8-byte 滑窗 attention   # 前端，可跨 patch
  -> Down-attn 4x（无 RoPE） -> [L/4, 640]
  -> Down-attn 4x（无 RoPE） -> [L/16, 640]                 # patch token
  -> 主层 Loop Transformer（<=16 步，自适应退出信号）       # patch 间因果，+RoPE(base_main)
  -> Up-attn 4x    -> [L/4, 640]                            # 单 K，不退化
  -> Up-attn 4x    -> [L, 640]
  -> + RoPE(64, base_front) -> 因果 8-byte 滑窗 attention   # 后端
  -> 分类头（复用 Embed，配置可选）-> logits[259]
  -> CE loss + 自适应退出辅助 loss
```

## 3. 词表与数据

- ✅ 词表 = 256 字节。
- ❓ 特殊 token 清单：💡 建议 `<bos>=256,<eos>=257,<pad>=258`，共 259；无需 `<unk>`。是否要 `<mask>` 待定。
- ✅ 上下文 8192 byte。注意中文 1 字 ≈ 3 byte，8192 byte ≈ 2730 汉字。
- 数据：UTF-8 → 字节序列 → 特殊 token 包裹 → 右移做 LM 目标。
- ✅ loss-mask（标准 SFT）：只在 assistant 文本字节 + 其结尾 EOS 算 loss；user 文本、BOS、PAD 全屏蔽（另存 `loss_mask.bin`，uint8）。

## 4. 前端编码器

### 4.1 嵌入层
- `Embed:(259,640)`，无 bias；是否 tie 到分类头见 §6。

### 4.2 因果滑窗 + RoPE
- ✅ **因果** 8-byte 滑窗（self + 前 7），**可跨 patch 边界**（只看过去，与 patch 间因果一致）。
- ✅ RoPE 只旋转前 `ROPE_DIM=64` 维，base = `rope_base`（byte 分辨率）。

### 4.3 两级 4x 下采样 attention
- ✅ 组内 4 token → 1 query：`Q_p = Wq(concat(x_{4p..4p+3}))`，`Wq:2560->640`；K/V 组内投影；输出 1 token。
- ✅ 组内非因果（4 个 k 全参与，N_t=4），组间独立/因果。
- ✅ **不加 RoPE**。
- 两次串联 = 16x 降采样。

## 5. 主层：Loop Transformer

### 5.1 结构
- ✅ 单层 Transformer block 循环执行，`max_loop=16`、`min_loop=1`。
- block = 统一注意力（§7，稠密）+ MoE（§8），残差/连接由 mHC 承担（§5.2）。
- ✅ **主层也加 RoPE**（patch 级位置），只旋转前 64 维。
- 💡 **RoPE base 缩放**：前端/后端 base 与主层 base 独立可配（`rope_base` vs `rope_base_main`）。
  💡 patch 位置 = byte/16，分辨率粗 16 倍，建议 `rope_base_main` 按 patch 因子缩小（如 `rope_base/16` 起步），但 RoPE 各频带 log 分布、无法精确等价，**当超参扫**。

### 5.2 mHC 连接（n 可配）+ step embedding
- ✅ mHC = **Manifold-Constrained Hyper-Connections**（DeepSeek arXiv:2512.24880，即 DeepSeek-V4 §2.2 采用的连接）。
- ✅ 主层状态 = **n 条并行残差流**（每条 d=640，总状态 n·640）；`n=mhc_n` 进 config，**先取 2 试试水**。
- ✅ 三个可学习映射：
  - `H_t^pre`：把 n 条流汇聚成 layer 输入；
  - `H_t^post`：把 layer 输出分发回 n 条流；
  - `H_t^res`：n 条流间横向混合（跳过 layer 计算，最关键组件）。
- ✅ 递推：`x_{t+1} = H_t^res · x_t + H_t^postᵀ · F(H_t^pre · x_t, W)`，`F` = attention + MoE。
- ✅ mHC 流形约束：`H^res` 投影到**双随机流形**（行/列和=1），保留恒等路径、防信号爆炸。
- ✅ **循环解耦**：`H^pre/H^post/H^res` 按 `mhc_loop_group_boundaries` 分组（组内共享、组间独立），**独立于**注意力分组配置。
- ✅ step embedding 注入区分「第几步」：建议 16 个向量覆盖 max_loop（独立于分组）。
- 💡 参数开销极小（n×n 标量混合为主）。

### 5.3 自适应退出（定位已明确）
- ✅ 退出输入 = 池化(残差前特征) + step embedding；`p_t = σ(Linear(pool(F(h_{t-1})) + step_emb_t))`，**逐 token**。
- ✅ **价值定位：省算力主要发生在推理端**。
  - 训练：**固定跑满 max_loop，不做物理跳过**（逐 token 跳过会带来非连续性、破坏 batched matmul 与 compile 图），每步只产出退出信号 + 辅助 loss 学「何时该退」。
  - 推理：按退出信号 **per-token 早退**，真正省 FLOPs/延迟（参考 ZDTaichu5.0-9B 的熵门控自适应循环）。非连续性用分桶/压实或 blockwise 调度处理。
- ✅ 辅助 loss：PonderNet 几何退出 + `λ·E[步数]` 惩罚晚退（CE 保证早退不掉点），首版 `λ≈1e-3`。

## 6. 后端解码器与输出头

### 6.1 两级 4x 上采样 attention
- ✅ 与下采样对称：`Linear(640->4·640)` 生成 4 个 query。
- ✅ **K/V 来自当前 patch token（单 K）**：因 softmax-free 门控（§7），`out_i = silu(q_i·K)/N_t·V` 中 `silu(q_i·K)` 各 q 不同，**单 K 不退化**。
  💡 提醒：4 个输出共线（都 ∝ V，仅标量不同），靠后续滑窗/二次上采样解耦；若实验发现信息不足，再回退到「当前 patch + 前邻 patch 跨 patch 上下文」方案。
- ✅ 上采样不加 RoPE（与下采样对称）。

### 6.2 后端滑窗 + 分类头
- ✅ **因果** 8-byte 滑窗 + RoPE(64)，可跨 patch（自回归只能看过去，与前端对称）。
- ✅ 分类头 `Linear(640->259)`，tie Embed 权重**配置可选**，默认开启。

## 7. 统一注意力（全模型所有注意力）

✅ 通用公式（softmax-free）：
```text
x_norm = RMSNorm_no_gain(x)          # ① 输入先 RMSNorm（无 γ）
q,k,v  = Wq·x_norm, Wk·x_norm, Wv·x_norm
q = RMSNorm_no_gain(q) · s_h        # ② q 再 RMSNorm，按头缩放 s_h
k = RMSNorm_no_gain(k)
scores = silu(q·kᵀ) / N_t           # 分数尺度由 q 侧按头 s_h 承担；N_t 实际参与 key 数
out = scores · v
```
- ✅ 4 头，**q:k=2:1 GQA**（4 q 头 / 2 kv 头）。
- ✅ 主层注意力**全稠密**（算满 q·k，softmax 换 silu 门控）。
- ✅ 滑窗/下采样/上采样复用同一公式（仅掩码与 q 生成方式不同）。
- ✅ 分数尺度**只保留 q 侧的按头 `s_h`**（初值 `head_dim^-0.5`）；原先乘在 silu 之后的按头标量 `a_h` 已删除——小分数区它与 `s_h` 只以乘积起作用（线性冗余），两路尺度会被 weight decay 来回兑换。`N_t`：**实际参与 v 加权求和的 k 的个数**（掩码后有效 key 计数，做均值化，**非 Σ silu**）。
- ✅ **注意力投影按循环分组解耦**：主层 `Wq/Wk/Wv/Wo` 按 `attn_loop_group_boundaries` 分组，默认 16 步分 **4 组**（边界 [0,2)/[2,5)/[5,10)/[10,16)，即步 0-1、2-4、5-9、10-15），**组内共享一套投影、组间独立**。
  - 参数：4 套 × 4 矩阵 × 640² ≈ 6.6M（原 1.6M），对 0.2B 影响可忽略。
  - MoE 专家权重**循环共享**（参数大头不按循环解耦，否则 16 倍爆炸）。
- 💡 `silu` 负区间为负，除以固定 N_t 是「加权平均」非凸组合，量级随 N_t 漂移——`s_h`（q 按头缩放）就是稳定量级用的，初始化建议 `s_h ≈ head_dim^{-0.5}` 附近。

## 8. MoE

- ✅ **128 独立专家 + 1 共享专家**（固定 128）。
- ✅ DeepSeek 偏置负载均衡（auxiliary-loss-free：每专家可学习 bias 加在路由分上，按负载动态调，无负载均衡 aux loss）。
- ✅ **top-k = 8**。
- ✅ **路由 gate = sqrtsoftplus**：`score_i = √(log(1+e^{x_i}))`（抄 DSV4）。
- ❓ 专家 FFN 结构：💡 SwiGLU gate-up（`640->m_exp->640`）。
- ✅ 共享专家输出直接累加（不经 router，始终激活）。
- ✅ 参数估算（d=640）：
  - 单专家 SwiGLU ≈ `3·640·m_exp`；`m_exp=768` → 1.475M/专家，×129（128+1 共享）≈ **190M**。
  - 注意力(4 组解耦) ~6.6M + 前端/后端 ~12M + 其余 <1M ≈ **210M ≈ 0.2B** ✅。

## 9. 优化器（Muon）

- ✅ 大部分参数 Muon 更新（DS 方案）。
- ✅ 规则：**2D 矩阵**（Wq/Wk/Wv/Wo、专家 gate/up/down、下采样 Wq、上采样 Wq、mHC 各映射矩阵）走 Muon；**非矩阵**（Embed、RMSNorm、各 bias、分类头、共享专家 bias、s_h、step embedding、退出分类器）走 **AdamW**。
- ✅ **尺度/路由/偏置参数不做 weight decay**（`weight_decay=0` 独立 param group）：mHC 的 pre/post/res、`s_h`、RMSNorm gain、`step_emb`/`exit_emb`/`byte_gate` 及所有 1-D 参数。
- ✅ `torch>=2.14` 内置 `torch.optim.Muon`。
- 💡 与 AMP bf16 配合：参数与 Muon 动量保持 fp32（master weight），autocast 只在前向降 bf16，无需 grad scaler。
- ❓ Muon `adjust_lr_fn` / MoE 专家是否单独 lr，待定（次要）。

## 10. 训练目标

- ✅ 主 loss：byte 级 CE（259 类）。
- ✅ 辅助 loss：自适应退出早退正则（§5.3，PonderNet 几何退出 + `λ·E[步数]`）。
- ✅ 负载均衡用 bias，无负载均衡 aux loss。

## 11. 训练循环调度 与 torch.compile

- ✅ 训练：**静态 for 循环（上限 16）跑满**，逐 token 退出信号只用于辅助 loss，**不物理跳过**——图结构不变，对 torch.compile 最友好。
- ✅ 推理：按退出信号 per-token 早退（真正省算力处）。
- ✅ 尽量 torch.compile；序列维动态用 `mark_dynamic`；无 1d conv（天然规避其动态形状坑）。
- 💡 MoE scatter/gather 用整块索引/`index_put`，避免逐 token 循环造成 graph break。
- ✅ **torch.compile 自动求导**：训练前设 `torch._dynamo.config.compiled_autograd = True`（编译 backward）与 `torch._dynamo.config.capture_scalar_outputs = True`（支持 `.item()` 读标量不打断图）。
- ✅ `torch.set_float32_matmul_precision("high")`（TF32 fp32 matmul，配合 bf16 AMP）。

## 12. 训练基础设施

### 12.1 日志（TensorBoard）
- ✅ **TensorBoard 格式**（`torch.utils.tensorboard.SummaryWriter`，pyproject 已带 tensorboard）。
- ✅ **默认 50 步刷一次**（`log_every=50`），记录 loss/aux loss/lr/grad_norm/MFU 等。

### 12.2 学习率调度
- ✅ **warmup + 余弦退火**：linear warmup（`warmup_steps`）→ cosine decay 到 `min_lr`（`max_steps`）。
- ✅ 支持配置；推荐 Muon 用 `lr≈3e-4`、`weight_decay≈0.1`（DS 风格）。

### 12.3 AMP（bfloat16）
- ✅ **bf16 autocast，不开 grad scaler**（bf16 指数位与 fp32 相同，无下溢风险，无需 loss scaling）。
- ✅ 参数/动量/master weight 保持 fp32，前向 autocast 降 bf16，反向梯度 fp32。
- 💡 `torch.compile` 与 autocast 配合使用（compile 后再 autocast）。

### 12.4 检查点（断点续炼）
- ✅ **断点续炼**：checkpoint 保存 model/optimizer/scheduler/RNG(seed)/step/exit 统计，resume 全量恢复。
- ✅ **config 副本随 checkpoint 同目录保存**（把 config 序列化（json/dict）拷贝到 ckpt 目录，便于复现与审计）。
- ✅ **滚动检查点**：只保留最近 `keep_last_k` 个 ckpt，自动滚动删除旧的（best 可另设单独保留）。

## 13. 配置草案（config schema）

```python
@dataclass
class SLMConfig:
    # 词表 / 数据
    vocab_size: int = 259            # 256 + 3 special
    max_len: int = 8192              # byte
    # 维度
    d_model: int = 640
    rope_dim: int = 64
    rope_base: float = 10000.0       # 前端/后端（byte 分辨率）
    rope_base_main: float = 10000.0  # 主层（patch 分辨率），建议 /16 起步扫
    # 滑窗
    swa_window: int = 8              # 因果，self+前7，可跨 patch
    # 下/上采样
    down_factor: int = 4
    n_down: int = 2                  # patch = 16 byte
    # 主层 Loop
    n_heads: int = 4
    n_kv_heads: int = 2              # q:k = 2:1 GQA
    max_loop: int = 16
    min_loop: int = 1
    mhc_n: int = 2                   # mHC 并行残差流数（先 2 试试水）
    attn_loop_group_boundaries: tuple[int, ...] = (2, 5, 10, 16),
                                     # 注意力投影循环分组解耦边界（左闭右开）
    mhc_loop_group_boundaries: tuple[int, ...] = (2, 5, 10, 16),
                                     # mHC 映射循环分组解耦边界（左闭右开，独立于注意力）
    # MoE
    n_experts: int = 128             # 固定 128
    n_shared: int = 1
    m_exp: int = 768                 # 0.2B 目标
    moe_topk: int = 8
    moe_gate: str = "sqrtsoftplus"
    # 输出
    tie_embedding: bool = True
    # 训练
    exit_lambda: float = 1e-3
    log_every: int = 50              # TensorBoard 刷日志步数
    lr: float = 3e-4
    weight_decay: float = 0.1
    warmup_steps: int = 1000
    max_steps: int = 100000
    min_lr: float = 0.0
    amp_dtype: str = "bfloat16"      # bf16，无需 grad scaler
    ckpt_dir: str = "checkpoints"
    keep_last_k: int = 3             # 滚动检查点，只留最近 k 个
    save_config_copy: bool = True    # ckpt 同目录存 config 副本
```

## 14. 待拍板问题清单（剩余，均可边搭边定）

1. **特殊 token 清单**（§3，建议 3 个，是否要 mask）。
2. **专家 FFN 结构与 m_exp 终值**（§8，建议 SwiGLU gate-up，m_exp=768 命中 0.2B）。
3. **RoPE base 缩放具体值**（§5.1，先扫 `rope_base/16`）。
4. Muon `adjust_lr_fn` / 专家 lr（§9，次要）。

## 15. 风险与设计张力

- **silu 门控稳定性**：负权重 + 固定 N_t 均值化，量级漂移靠 `s_h` 与初始化控制。
- **16x 降采样信息瓶颈**：主层 1 token 只见 16 byte 聚合表征，上采样单 K 输出共线，靠二次上采样+滑窗解耦；若信息不足回退跨 patch 上采样。
- **patch 因果 vs 局部非因果**：前端/后端滑窗是因果的（可跨 patch 回看），下/上采样组内非因果——各掩码需严格区分，避免未来泄漏（生成时逐 patch 产出、patch 内最终字节预测仍因果）。
- **循环+退出+compile 耦合**：训练静态跑满、推理才早退，才同时拿到早退收益与 compile 提速。
- **MoE 是参数/内存大头**：0.2B 中 ~190M 在 MoE，先按 §8 公式锁定 m_exp 再动工。
- **mHC 多流状态开销**：主层状态从 d 扩到 n·d（n=2 时 1280），推理时激活/KV 内存按流数放大，n 从 2 起步验证后再考虑放大。
- **循环分组解耦 vs 参数效率**：注意力投影 4 组解耦只加 ~5M，可忽略；MoE 若也按循环解耦会 16 倍爆炸，故 MoE 保持共享（已定）。

---

核心需求已收敛：规模 0.2B / 8K byte、128 专家 + sqrtsoftplus、mHC(n=2 可配, 循环分组解耦)、softmax-free 注意力（s_h 按头、N_t 均值化、投影 4 组解耦）、PonderNet 早退、TensorBoard + warmup/cosine + bf16 AMP + 断点续炼 + 滚动检查点。下一步即可定稿 config 并搭 `src/slm/` 骨架。
