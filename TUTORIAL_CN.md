# AdaMem 架构全解析：逐函数深度讲解

> 本文档按照构建 AdaMem 的逻辑顺序，逐模块、逐函数讲解整个代码库。每个函数均附源码定位（文件:行号），方便随时跳转到源码阅读。

---

## 目录

- [0. 总体架构概览](#0-总体架构概览)
- [1. 配置系统 (config.py)](#1-配置系统-configpy)
- [2. 数据层：文本分块 (data/chunking.py)](#2-数据层文本分块-datachunkingpy)
- [3. Stage A：ChunkEncoder (models/chunk_encoder.py)](#3-stage-achunkencoder-modelschunk_encoderpy)
- [4. Stage B：LatentResampler (models/resampler.py)](#4-stage-blatentresampler-modelsresamplerpy)
- [5. 维度投影 (models/projection.py)](#5-维度投影-modelsprojectionpy)
- [6. Stage C：解码器接口](#6-stage-c解码器接口)
  - [6.1 SoftPrefixInterface (interfaces/soft_prefix.py)](#61-softprefixinterface)
  - [6.2 PrefixKVInterface (interfaces/prefix_kv.py)](#62-prefixkvinterface)
- [7. 主管线：AdaMem (models/adamem.py)](#7-主管线adamem-modelsadamempy)
- [8. 损失函数 (training/losses.py)](#8-损失函数-traininglossespy)
- [9. 训练器 (training/trainer.py)](#9-训练器-trainingtrainerpy)
- [10. 数据管线](#10-数据管线)
  - [10.1 Phase 1 预训练数据 (data/pretraining.py)](#101-phase-1-预训练数据)
  - [10.2 Phase 2 任务数据 (data/task_data.py)](#102-phase-2-任务数据)
- [11. 评测系统](#11-评测系统)
  - [11.1 评测指标 (evaluation/metrics.py)](#111-评测指标)
  - [11.2 Benchmark 运行器 (evaluation/benchmarks.py)](#112-benchmark-运行器)
- [12. 工具函数 (utils/)](#12-工具函数-utils)
- [13. 数据流总结：一个样本的完整旅程](#13-数据流总结一个样本的完整旅程)
- [14. 设计哲学总结](#14-设计哲学总结)
- [15. 学术谱系：CLIP → Flamingo → BLIP-2 → AdaMem](#15-学术谱系clip--flamingo--blip-2--adamem)

---

## 0. 总体架构概览

AdaMem 是一个**查询自适应的潜在工作记忆**系统，核心思想：把任意长度的上下文压缩成固定 K 个软记忆 token，且这 K 个 token 是**根据当前查询动态生成的**。

```
长上下文 ──分块──> ChunkEncoder ──> 粗粒度记忆 H  (可缓存，与查询无关)
                                         │
查询 q ────────────────────> LatentResampler(H, q) ──> K 个记忆 token Z
                                                            │
                                                [Z ; q] ──> 冻结的 LLM ──> 答案
```

**三个阶段：**
| 阶段 | 模块 | 功能 | 是否可缓存 |
|------|------|------|-----------|
| Stage A | ChunkEncoder | 把长上下文编码为 M 个粗粒度向量 | 是（离线计算一次，多次复用） |
| Stage B | LatentResampler | 根据查询从 M 个向量中提取 K 个记忆 token | 否（每次查询需重新计算） |
| Stage C | SoftPrefixInterface / PrefixKVInterface | 将 K 个记忆 token 注入冻结的 LLM | LLM 冻结不训练 |

**三阶段训练：**
| 阶段 | 目标 | 冻结策略 |
|------|------|---------|
| Phase 1 | 续写 + KL 蒸馏 | LLM 冻结 |
| Phase 2 | 答案 NLL + 对比 + 多样性 | LLM 冻结 |
| Phase 3 | 同 Phase 2，解冻 LLM 顶部 2-4 层 | 部分解冻 |

---

## 1. 配置系统 (config.py)

> 源码: `adamem/config.py`

配置系统使用 Python dataclass 构建，支持 YAML 序列化/反序列化，是整个项目的参数中枢。

### 1.1 `ChunkEncoderConfig` (config.py:12-22)

```python
@dataclass
class ChunkEncoderConfig:
    n_layers: int = 4           # Transformer encoder 层数
    n_heads: int = 8            # 注意力头数
    summary_per_chunk: int = 2  # S: 每个 chunk 输出几个摘要向量
    chunk_size: int = 256       # P: 每个 chunk 包含几个 token
    dropout: float = 0.0
    init_from_llm_layers: int | None = None  # 可选：从 LLM 的前 N 层初始化
```

**关键设计：**
- `summary_per_chunk (S)` 控制压缩率。若 S=2、P=256，则每 256 个 token 被压缩为 2 个向量。
- `init_from_llm_layers` 允许用 LLM 自己的浅层 Transformer 来初始化 ChunkEncoder，利用已有的语言理解能力。

### 1.2 `ResamplerConfig` (config.py:25-33)

```python
@dataclass
class ResamplerConfig:
    type: Literal["film", "cross_attn_only"] = "film"  # 使用哪种 resampler
    n_latents: int = 32   # K: 最终输出几个记忆 token
    n_layers: int = 2     # Resampler 层数
    n_heads: int = 8
    dropout: float = 0.0
```

**关键设计：**
- `n_latents (K)` 是最终送给 LLM 的记忆 token 数量，决定了解码器的固定预算。默认 32 意味着无论原始上下文多长，LLM 只看到 32 个 token。
- `type="film"` 使用 FiLM 调制进行查询条件化；`"cross_attn_only"` 是消融对照组，不使用查询条件。

### 1.3 `ProjectionConfig` (config.py:36-41)

```python
@dataclass
class ProjectionConfig:
    type: Literal["linear", "mlp"] = "mlp"
```

控制从 encoder 维度到 LLM 维度的映射方式。`"mlp"` 采用双层 MLP（借鉴 LLaVA），`"linear"` 是单层线性映射。

### 1.4 `DecoderInterfaceConfig` (config.py:44-50)

```python
@dataclass
class DecoderInterfaceConfig:
    type: Literal["soft_prefix", "prefix_kv"] = "soft_prefix"
    inject_layers: list[int] = field(default_factory=lambda: [0, 1, 2, 3])
```

控制记忆 token 如何注入 LLM：
- `"soft_prefix"`：直接拼接在输入 embedding 前面（主方案）
- `"prefix_kv"`：注入到 LLM 指定层的 KV cache 中（实验方案）

### 1.5 `ModelConfig` (config.py:53-63)

```python
@dataclass
class ModelConfig:
    base_llm: str = "Qwen/Qwen2.5-0.5B"
    d_model: int = 896    # Encoder 隐藏维度
    d_llm: int = 896      # LLM 隐藏维度
    chunk_encoder: ChunkEncoderConfig = ...
    resampler: ResamplerConfig = ...
    projection: ProjectionConfig = ...
    decoder_interface: DecoderInterfaceConfig = ...
```

整合所有子模块的配置。`d_model` 和 `d_llm` 在 Qwen2.5-0.5B 中相同（896），但如果用更大的 LLM（如 7B），d_llm 会不同，这时 Projection 层就负责对齐维度。

### 1.6 训练配置 (config.py:66-126)

三阶段训练各有独立配置：

**`Phase1Config`** (config.py:66-77):
- `alpha = 0.5`：蒸馏损失权重
- `freeze_llm = True`：Phase 1 冻结 LLM

**`Phase2Config`** (config.py:80-92):
- `beta = 0.1`：对比损失权重
- `gamma = 0.01`：多样性损失权重
- `max_context_len = 8192`：Phase 2 支持更长上下文

**`Phase3Config`** (config.py:95-105):
- `lr_encoder / lr_decoder`：编码器和解码器使用不同学习率
- `unfreeze_top_n_layers = 2`：解冻 LLM 顶部 2 层

**`TrainingConfig`** (config.py:108-126): 全局训练设置，包括种子、混合精度、梯度裁剪、日志频率、checkpoint 频率等。

**`DataConfig`** (config.py:129-145): 数据管线设置，包括预训练数据集、任务数据集、上下文/查询/答案的最大长度等。

### 1.7 `AdaMemConfig` (config.py:148-188) — 顶层配置

```python
@dataclass
class AdaMemConfig:
    model: ModelConfig
    training: TrainingConfig
    data: DataConfig
```

**关键方法：**

#### `from_yaml(path)` (config.py:156-160)
从 YAML 文件加载配置。内部调用 `from_dict`。

#### `from_dict(d)` (config.py:163-182)
从嵌套字典构建配置。**难点在于**：dataclass 的嵌套结构需要手动拆解。代码使用字典推导式过滤掉子配置的 key，然后分别实例化子 dataclass：

```python
model_cfg = ModelConfig(
    **{k: v for k, v in d.get("model", {}).items()
       if k not in ("chunk_encoder", "resampler", ...)},  # 过滤掉子配置 key
    chunk_encoder=ChunkEncoderConfig(**d.get("model", {}).get("chunk_encoder", {})),
    ...
)
```

#### `to_yaml(path)` (config.py:184-188)
将配置序列化为 YAML 文件，使用 `dataclasses.asdict()` 递归转换。

---

## 2. 数据层：文本分块 (data/chunking.py)

> 源码: `adamem/data/chunking.py`

这是整个系统的数据基础——把一段长文本切成等长的块（chunk），为 ChunkEncoder 准备输入。

### 2.1 `chunk_token_ids(token_ids, chunk_size, pad_id)` (chunking.py:14-61)

**功能：** 将一维 token ID 序列切分成 [N, P] 形状的固定大小块。

**参数：**
- `token_ids`: 一维 token 序列（list 或 Tensor）
- `chunk_size (P)`: 每个 chunk 的 token 数
- `pad_id`: 最后一个 chunk 不够长时的填充 token

**核心逻辑：**

```python
# 1. 展平输入
token_ids = token_ids.flatten()
total_len = token_ids.shape[0]

# 2. 计算需要的 padding 长度
pad_len = (chunk_size - total_len % chunk_size) % chunk_size
n_chunks = (total_len + pad_len) // chunk_size

# 3. 先建 mask（padding 前全是 True）
mask = torch.ones(total_len + pad_len, dtype=torch.bool)

# 4. 填充并标记 padding 位置
if pad_len > 0:
    token_ids = torch.cat([token_ids, torch.full((pad_len,), pad_id)])
    mask[total_len:] = False

# 5. reshape 为 [N, P]
chunk_ids = token_ids.view(n_chunks, chunk_size)
chunk_mask = mask.view(n_chunks, chunk_size)
```

**边界处理：** 空输入返回一个全 padding 的 chunk。

**返回：**
- `chunk_ids: [N, P]` — token ID 矩阵
- `chunk_mask: [N, P]` — 布尔 mask（True=真实 token，False=padding）

### 2.2 `ChunkedDocument` (chunking.py:64-127)

**功能：** 一个 dataclass 包装器，封装分块后的文档，附带元数据。

**属性：**
- `chunk_ids: [N, P]`
- `chunk_mask: [N, P]`
- `metadata: dict`

**属性方法：**
- `n_chunks` (chunking.py:79-82): 返回 N
- `chunk_size` (chunking.py:84-87): 返回 P
- `total_real_tokens` (chunking.py:89-92): 返回非 padding token 总数

**类方法：**

#### `from_token_ids(token_ids, chunk_size, pad_id, metadata)` (chunking.py:94-119)
工厂方法，从一维 token 序列构建 `ChunkedDocument`，内部调用 `chunk_token_ids`。

**实例方法：**

#### `to(device)` (chunking.py:121-127)
将张量移到指定设备（GPU/CPU），返回新实例（不修改原始对象）。

---

## 3. Stage A：ChunkEncoder (models/chunk_encoder.py)

> 源码: `adamem/models/chunk_encoder.py`

Stage A 的核心：将每个 text chunk 独立编码为 S 个可学习的摘要向量。输出与查询无关，因此可以离线预计算并缓存。

### 3.1 `ChunkEncoder.__init__` (chunk_encoder.py:24-52)

```python
def __init__(self, d_model: int, config: ChunkEncoderConfig | None = None):
```

**初始化的组件：**

1. **`summary_tokens`** (chunk_encoder.py:32-34):
   ```python
   self.summary_tokens = nn.Parameter(torch.randn(self.S, d_model) * 0.02)
   ```
   - 形状: `[S, D]`，S 个可学习的摘要 token
   - 这些 token 会被 prepend 到每个 chunk 前面，训练时学会"吸收"该 chunk 的信息
   - 类似 CLS token 的思想，但有 S 个

2. **`pos_embed`** (chunk_encoder.py:39-41):
   ```python
   self.pos_embed = nn.Parameter(torch.randn(1, 1, self.S + self.P, d_model) * 0.02)
   ```
   - 形状: `[1, 1, S+P, D]`，可广播到 `[B, N, S+P, D]`
   - 为什么需要？PyTorch 的 TransformerEncoder 没有内置位置编码，没有这个位置嵌入，模型无法区分摘要 token 和内容 token 的位置

3. **`encoder`** (chunk_encoder.py:43-51):
   ```python
   layer = nn.TransformerEncoderLayer(
       d_model=d_model, nhead=config.n_heads,
       dim_feedforward=d_model * 4,
       batch_first=True, norm_first=True,  # Pre-LN 架构
   )
   self.encoder = nn.TransformerEncoder(layer, num_layers=config.n_layers)
   ```
   - 使用 Pre-LN（`norm_first=True`），训练更稳定
   - FFN 隐藏维度是 `d_model * 4`（标准做法）

4. **`out_norm`** (chunk_encoder.py:52):
   - 最终的 LayerNorm，对输出进行归一化

### 3.2 `ChunkEncoder.forward` (chunk_encoder.py:54-96)

```python
def forward(self, chunk_embeds: torch.Tensor, chunk_mask: torch.Tensor | None = None) -> torch.Tensor:
    # 输入: [B, N, P, D]  输出: [B, M, D]  (M = N * S)
```

**完整流程：**

**Step 1: Prepend 摘要 token** (chunk_encoder.py:72-74)
```python
summ = self.summary_tokens.unsqueeze(0).unsqueeze(0).expand(B, N, S, D)
x = torch.cat([summ, chunk_embeds], dim=2)  # [B, N, S+P, D]
```
每个 chunk 前面拼上 S 个摘要 token，序列变成 `[summary_1, ..., summary_S, token_1, ..., token_P]`。

**Step 2: 加位置嵌入** (chunk_encoder.py:77-78)
```python
x = x + self.pos_embed[:, :, :seq_len, :]
```
位置嵌入通过广播加到每个 batch 和每个 chunk 上。

**Step 3: 构建注意力 mask** (chunk_encoder.py:81-88)
```python
if chunk_mask is not None:
    summ_mask = chunk_mask.new_ones(B, N, S)  # 摘要 token 永远有效
    full_mask = torch.cat([summ_mask, chunk_mask], dim=2)
    pad_mask = ~full_mask  # TransformerEncoder 约定 True=忽略
    pad_mask = rearrange(pad_mask, "b n l -> (b n) l")
```
- 摘要 token 的 mask 恒为 True（有效），因为它们不是 padding
- PyTorch TransformerEncoder 的 `src_key_padding_mask` 约定 True 表示需要忽略的位置
- 使用 `einops.rearrange` 将 `[B, N, L]` 合并为 `[B*N, L]`

**Step 4: 通过 Transformer 编码** (chunk_encoder.py:90-91)
```python
x = rearrange(x, "b n l d -> (b n) l d")
x = self.encoder(x, src_key_padding_mask=pad_mask)
```
所有 chunk 被展平为一个大 batch，独立经过 Transformer 编码。

**Step 5: 提取摘要位置 + 输出归一化** (chunk_encoder.py:93-96)
```python
x = x[:, :S, :]          # 只取前 S 个位置（摘要 token 的输出）
x = self.out_norm(x)
return rearrange(x, "(b n) s d -> b (n s) d", b=B, n=N)
```
- 丢弃内容 token 的输出，只保留摘要 token 的编码结果
- `rearrange` 将 `[B*N, S, D]` 重排为 `[B, N*S, D]` = `[B, M, D]`

**设计直觉：** 每个 chunk 的 P 个 token 通过自注意力交互，最终把信息"汇聚"到前面的 S 个摘要 token 中。类似于 BERT 使用 [CLS] token 汇聚句子信息。

### 3.3 `ChunkEncoder.encode_long_context` (chunk_encoder.py:98-129)

```python
def encode_long_context(self, token_embeds: torch.Tensor, attention_mask=None) -> torch.Tensor:
    # 输入: [B, L, D]  输出: [B, M, D]
```

**便利方法：** 接受一个平铺的长序列 embedding，自动分块后调用 `forward`。

**核心逻辑：**
1. **Padding 到 P 的整数倍** (chunk_encoder.py:117-121):
   ```python
   pad_len = (P - L % P) % P
   if pad_len > 0:
       token_embeds = nn.functional.pad(token_embeds, (0, 0, 0, pad_len))
       attention_mask = nn.functional.pad(attention_mask, (0, pad_len), value=False)
   ```
   - 使用 `F.pad` 在序列末尾补零
   - mask 对应位置设为 False

2. **Reshape 为 chunk 格式** (chunk_encoder.py:123-128):
   ```python
   chunks = rearrange(token_embeds, "b (n p) d -> b n p d", p=P)
   mask = rearrange(attention_mask, "b (n p) -> b n p", p=P)
   ```

3. **调用 forward** (chunk_encoder.py:129)

---

## 4. Stage B：LatentResampler (models/resampler.py)

> 源码: `adamem/models/resampler.py`

Stage B 的核心：将 M 个粗粒度记忆向量压缩为 K 个记忆 token，**条件化于查询 q**。这是 AdaMem 的灵魂所在——它让记忆变得"自适应"。

### 4.1 注册表系统 (resampler.py:17-38)

```python
_RESAMPLER_REGISTRY: dict[str, type[BaseResampler]] = {}

def register_resampler(name: str):
    def wrapper(cls):
        _RESAMPLER_REGISTRY[name] = cls
        return cls
    return wrapper

def build_resampler(d_model: int, config: ResamplerConfig) -> BaseResampler:
    cls = _RESAMPLER_REGISTRY.get(config.type)
    return cls(d_model=d_model, config=config)
```

**设计模式：** 工厂 + 注册表。通过 `@register_resampler("film")` 装饰器注册新的 resampler 变体，`build_resampler` 根据配置的 `type` 字段查找并实例化对应的类。这使得扩展新变体（如 DiffMem）非常方便。

### 4.2 `ResamplerOutput` (resampler.py:44-46)

```python
class ResamplerOutput(NamedTuple):
    memory_tokens: torch.Tensor      # [B, K, D]
    cross_attn_weights: torch.Tensor | None  # [B, K, M]
```

使用 `NamedTuple` 作为输出容器，包含记忆 token 和交叉注意力权重（用于对比损失）。

### 4.3 `BaseResampler` (resampler.py:52-69)

抽象基类，定义了 `forward` 接口。所有 resampler 变体都必须实现这个方法。

### 4.4 `LatentResampler` (film 变体) — 主要实现 (resampler.py:75-174)

这是 AdaMem 最核心的组件，使用 FiLM（Feature-wise Linear Modulation）实现查询条件化。

#### `__init__` (resampler.py:85-136)

**初始化的组件：**

1. **`latent_queries`** (resampler.py:91-93):
   ```python
   self.latent_queries = nn.Parameter(torch.randn(config.n_latents, d_model) * 0.02)
   ```
   - 形状: `[K, D]`，K 个可学习的潜在查询
   - 类似 DETR 的 object queries 或 Perceiver 的 latent array

2. **`query_pool`** (resampler.py:98):
   ```python
   self.query_pool = nn.Linear(d_model, 1)
   ```
   - 注意力池化：将变长查询序列压缩为单个向量
   - 为什么不用简单的 mean pooling？因为多跳问题中不同 token 的重要性不同，注意力池化能学会"哪些 query token 对 FiLM 调制更重要"

3. **每层的组件** (resampler.py:100-134):
   ```python
   for _ in range(config.n_layers):
       self.layers.append(nn.ModuleDict({
           "film":       nn.Sequential(nn.Linear(d_model, d_model * 2), nn.GELU()),
           "self_attn":  nn.MultiheadAttention(d_model, ...),
           "cross_attn": nn.MultiheadAttention(d_model, ...),
           "ffn":        nn.Sequential(Linear, GELU, Linear),
           "norm1":      nn.LayerNorm(d_model),
           "norm2":      nn.LayerNorm(d_model),
           "norm3":      nn.LayerNorm(d_model),
       }))
   ```

   每层包含四个核心操作：
   - **FiLM**: 从查询向量生成 `(gamma, beta)` 对，用于调制潜在查询
   - **Self-attention**: 潜在 slot 之间的信息交换
   - **Cross-attention**: 潜在 slot 关注粗粒度记忆（信息提取的关键步骤）
   - **FFN**: 前馈网络

#### `forward` (resampler.py:138-174)

```python
def forward(self, coarse_memory, query_emb) -> ResamplerOutput:
    # coarse_memory: [B, M, D],  query_emb: [B, Lq, D]
```

**Step 1: 初始化潜在查询** (resampler.py:143-144)
```python
z = self.latent_queries.unsqueeze(0).expand(B, -1, -1)  # [B, K, D]
```

**Step 2: 注意力池化查询** (resampler.py:147-149)
```python
pool_scores = self.query_pool(query_emb).squeeze(-1)  # [B, Lq]
pool_weights = F.softmax(pool_scores, dim=-1)           # [B, Lq]
q_pool = torch.einsum("bl,bld->bd", pool_weights, query_emb)  # [B, D]
```
- `query_pool` 线性层将每个 query token 映射为标量分数
- softmax 归一化为注意力权重
- 加权求和得到单个查询表示向量 `q_pool [B, D]`

**Step 3: 逐层处理** (resampler.py:151-171)

每层的四步操作：

**a) FiLM 调制** (resampler.py:153-156)
```python
film_out = layer["film"](q_pool)           # [B, 2D]
gamma, beta = film_out.chunk(2, dim=-1)     # 各 [B, D]
z = z * (1 + gamma.unsqueeze(1)) + beta.unsqueeze(1)
```
FiLM（Feature-wise Linear Modulation）是条件化的关键：
- `gamma` 做缩放（乘法调制）
- `beta` 做偏移（加法调制）
- `1 + gamma` 确保初始化时（gamma≈0）接近恒等变换，训练稳定
- **直觉**：查询"告诉"潜在 slot 应该关注什么样的信息

**b) Self-attention** (resampler.py:159-160)
```python
z_normed = layer["norm1"](z)
z = z + layer["self_attn"](z_normed, z_normed, z_normed, need_weights=False)[0]
```
- Pre-LN + 残差连接
- K 个 slot 之间相互交流，协调各自应该关注的记忆区域
- **目的**：避免多个 slot 关注相同区域（配合 DiversityLoss）

**c) Cross-attention** (resampler.py:163-167)
```python
z_normed = layer["norm2"](z)
cross_out, attn_weights = layer["cross_attn"](
    z_normed, coarse_memory, coarse_memory, need_weights=True
)
z = z + cross_out
```
- Q=潜在查询, K=V=粗粒度记忆
- `need_weights=True`：返回注意力权重 `[B, K, M]`，用于对比损失
- **核心操作**：每个 slot 从 M 个粗粒度记忆中选择性提取信息

**d) FFN** (resampler.py:170-171)
```python
z_normed = layer["norm3"](z)
z = z + layer["ffn"](z_normed)
```

**Step 4: 输出归一化** (resampler.py:173-174)
```python
z = self.out_norm(z)
return ResamplerOutput(memory_tokens=z, cross_attn_weights=attn_weights)
```
- 返回最后一层的 cross-attention 权重（用于对比损失和多样性损失）

### 4.5 `CrossAttentionResampler` (消融变体) (resampler.py:180-241)

```python
@register_resampler("cross_attn_only")
class CrossAttentionResampler(BaseResampler):
```

与 `LatentResampler` 的区别：**没有 FiLM 调制**。潜在查询不接收任何查询信号，完全基于自身学到的固定模式来提取记忆。

这是消融实验的对照组，用来验证查询自适应性的贡献（假设 H1）。

---

## 5. 维度投影 (models/projection.py)

> 源码: `adamem/models/projection.py`

当 encoder 维度 (d_model) 和 LLM 维度 (d_llm) 不同时，需要一个投影层来对齐。

### 5.1 `build_projection(d_encoder, d_llm, config)` (projection.py:10-17)

工厂函数，根据 `config.type` 构建投影层。

### 5.2 `LinearProjection` (projection.py:20-27)

```python
class LinearProjection(nn.Module):
    def __init__(self, d_in, d_out):
        self.proj = nn.Linear(d_in, d_out)
        self.norm = nn.LayerNorm(d_out)

    def forward(self, x):
        return self.norm(self.proj(x))
```
单层线性映射 + LayerNorm。简单有效。

### 5.3 `MLPProjection` (projection.py:30-43)

```python
class MLPProjection(nn.Module):
    def __init__(self, d_in, d_out):
        self.net = nn.Sequential(
            nn.Linear(d_in, d_out),
            nn.GELU(),
            nn.Linear(d_out, d_out),
            nn.LayerNorm(d_out),
        )
```
双层 MLP，借鉴 LLaVA 的做法。中间有 GELU 非线性，能学到更复杂的映射。

---

## 6. Stage C：解码器接口

### 6.1 SoftPrefixInterface

> 源码: `adamem/models/interfaces/soft_prefix.py`

**主方案**：把记忆 token 直接拼接到解码器输入前面。

#### `SoftPrefixOutput` (soft_prefix.py:11-15)

```python
@dataclass
class SoftPrefixOutput:
    logits: torch.Tensor   # [B, L, V]  (L = K + Ld)
    loss: torch.Tensor | None
    memory_len: int        # K，记录有多少前缀位置
```

#### `SoftPrefixInterface.forward` (soft_prefix.py:28-85)

```python
def forward(self, llm, memory_tokens, decoder_input_ids, decoder_attention_mask=None, labels=None):
```

**Step 1: 获取解码器 embedding** (soft_prefix.py:51)
```python
decoder_embeds = llm.get_input_embeddings()(decoder_input_ids)  # [B, Ld, D]
```

**Step 2: 拼接记忆前缀** (soft_prefix.py:54)
```python
inputs_embeds = torch.cat([memory_tokens, decoder_embeds], dim=1)  # [B, K+Ld, D]
```
LLM 看到的序列是：`[mem_1, ..., mem_K, q_1, ..., q_Lq, a_1, ..., a_La]`

**Step 3: 构建注意力 mask** (soft_prefix.py:57-64)
```python
mem_mask = memory_tokens.new_ones(B, K, dtype=torch.long)  # 记忆 token 永远可见
full_mask = torch.cat([mem_mask, decoder_attention_mask.long()], dim=1)
```

**Step 4: 构建 labels（mask 掉记忆前缀位置）** (soft_prefix.py:67-72)
```python
if labels is not None:
    mem_labels = torch.full((B, K), -100, ...)  # -100 = 忽略
    full_labels = torch.cat([mem_labels, labels], dim=1)
```
- 记忆前缀位置的 label 设为 -100（PyTorch 交叉熵会跳过这些位置）
- 只在真正的答案 token 上计算损失

**Step 5: 通过 LLM** (soft_prefix.py:75-79)
```python
outputs = llm(inputs_embeds=inputs_embeds, attention_mask=full_mask, labels=full_labels)
```
使用 `inputs_embeds` 而不是 `input_ids`，因为记忆 token 没有对应的 token ID。

### 6.2 PrefixKVInterface

> 源码: `adamem/models/interfaces/prefix_kv.py`

**实验方案**：将记忆注入 LLM 指定层的 KV cache，而不是拼接在输入前。

#### `PrefixKVInterface.__init__` (prefix_kv.py:30-41)

```python
self.kv_projectors = nn.ModuleDict()
for layer_idx in inject_layers:
    self.kv_projectors[str(layer_idx)] = nn.Linear(
        d_llm, 2 * n_heads * head_dim, bias=False
    )
```
- 为每个需要注入的 LLM 层创建一个线性投影层
- 投影输出包含 K 和 V 两部分（所以维度是 `2 * n_heads * head_dim`）

#### `_build_past_key_values` (prefix_kv.py:43-69)

```python
def _build_past_key_values(self, memory_tokens, num_llm_layers):
```

**功能：** 构建 HuggingFace 格式的 `past_key_values` 元组。

**核心逻辑：**
```python
for layer_idx in range(num_llm_layers):
    if layer_idx in self.inject_layers:
        kv = proj(memory_tokens)                           # [B, K, 2*n_heads*head_dim]
        kv = kv.view(B, K, 2, self.n_heads, self.head_dim)
        k, v = kv[:, :, 0], kv[:, :, 1]                   # 各 [B, K, n_heads, head_dim]
        k = k.transpose(1, 2)                              # [B, n_heads, K, head_dim]
        past_kvs.append((k.contiguous(), v.contiguous()))
    else:
        # 非注入层放空 tensor
        past_kvs.append((empty, empty))
```

**设计思路：**
- 只在指定的浅层注入记忆（默认前 4 层），深层不注入
- 非注入层使用空 KV，不干扰 LLM 原有的注意力模式
- 利用 HuggingFace 的 `past_key_values` 接口，无需修改 LLM 代码

#### `forward` (prefix_kv.py:71-102)

```python
def forward(self, llm, memory_tokens, decoder_input_ids, ...):
    past_key_values = self._build_past_key_values(memory_tokens, num_llm_layers)
    # 扩展注意力 mask 以包含记忆 KV 位置
    attention_mask = torch.cat([mem_mask, decoder_attention_mask], dim=1)
    outputs = llm(input_ids=decoder_input_ids, attention_mask=attention_mask,
                  past_key_values=past_key_values, labels=labels)
```

与 SoftPrefix 的区别：这里使用 `input_ids`（不是 `inputs_embeds`），因为记忆不在输入序列中，而是作为额外的 KV cache。

---

## 7. 主管线：AdaMem (models/adamem.py)

> 源码: `adamem/models/adamem.py`

这是整合所有组件的主类，把 Stage A → B → C 串联起来。

### 7.1 `AdaMemOutput` (adamem.py:20-28)

```python
@dataclass
class AdaMemOutput:
    logits: torch.Tensor              # [B, L, V]
    loss: torch.Tensor | None
    coarse_memory: torch.Tensor       # [B, M, D]
    memory_tokens: torch.Tensor       # [B, K, D]
    cross_attn_weights: torch.Tensor | None  # [B, K, M]
```

把所有中间结果和最终输出打包在一起，方便训练时计算各种损失。

### 7.2 `AdaMem.__init__` (adamem.py:41-79)

```python
def __init__(self, config: ModelConfig):
    # Stage A
    self.chunk_encoder = ChunkEncoder(d_model=config.d_model, config=config.chunk_encoder)
    # Stage B
    self.resampler = build_resampler(d_model=config.d_model, config=config.resampler)
    # Projection
    self.projection = build_projection(d_encoder=config.d_model, d_llm=config.d_llm, config=config.projection)
    # Stage C
    if config.decoder_interface.type == "soft_prefix":
        self.decoder_interface = SoftPrefixInterface()
    elif config.decoder_interface.type == "prefix_kv":
        self.decoder_interface = PrefixKVInterface(...)
    # LLM 和 tokenizer 通过 setup_llm() 延迟加载
    self.llm = None
    self.tokenizer = None
```

**设计选择：** LLM 不在 `__init__` 中加载，而是通过 `setup_llm()` 延迟加载。这样在单元测试中可以传入 mock LLM，不必下载真实模型。

### 7.3 `setup_llm` (adamem.py:81-123)

```python
def setup_llm(self, llm_name_or_path=None, llm=None, tokenizer=None, freeze=True, dtype=torch.bfloat16):
```

**两种模式：**
1. 传入 `llm_name_or_path`：自动通过 HuggingFace 加载
2. 传入 `llm` + `tokenizer`：使用外部预加载的模型（测试或多模型共享）

**PrefixKV 适配** (adamem.py:107-120):
```python
if isinstance(self.decoder_interface, PrefixKVInterface) and self.llm is not None:
    # 从 LLM config 中读取真实的 n_heads, head_dim
    # 重建 PrefixKVInterface 确保维度正确
    self.decoder_interface = PrefixKVInterface(d_llm=hidden_size, n_heads=n_heads, ...)
```
因为 `__init__` 时还不知道 LLM 的真实维度，PrefixKV 的投影层可能维度不对，所以在 `setup_llm` 时重建。

### 7.4 `freeze_llm` (adamem.py:125-129)

```python
def freeze_llm(self):
    for param in self.llm.parameters():
        param.requires_grad = False
```

冻结 LLM 所有参数。Phase 1 和 2 训练时 LLM 完全不更新。

### 7.5 `unfreeze_llm_top_layers` (adamem.py:131-145)

```python
def unfreeze_llm_top_layers(self, n_layers: int):
    # 兼容 HuggingFace 的两种 LLM 架构
    if hasattr(self.llm, "model") and hasattr(self.llm.model, "layers"):
        layers = self.llm.model.layers       # Qwen, LLaMA 风格
    elif hasattr(self.llm, "transformer") and hasattr(self.llm.transformer, "h"):
        layers = self.llm.transformer.h      # GPT-2 风格
    for layer in layers[-n_layers:]:
        for param in layer.parameters():
            param.requires_grad = True
```

Phase 3 使用：只解冻 LLM 最顶部的 N 层，让它们适应记忆 token 的表示。

### 7.6 `get_llm_embeddings` (adamem.py:147-149)

```python
def get_llm_embeddings(self, input_ids):
    return self.llm.get_input_embeddings()(input_ids)
```

从 LLM 的 embedding 层获取 token embedding。ChunkEncoder 和 Resampler 都需要这个。

### 7.7 `encode_context` (Stage A 入口) (adamem.py:154-179)

```python
def encode_context(self, context_ids, context_mask=None) -> torch.Tensor:
    # context_ids: [B, L] 或 [B, N, P]  →  coarse_memory: [B, M, D]
```

**流程：**
1. **处理预分块输入** (adamem.py:170-174): 如果输入已经是 `[B, N, P]`（来自数据管线），先 reshape 为 `[B, N*P]`
2. **获取 token embedding** (adamem.py:176-178):
   ```python
   with torch.no_grad():  # embedding 层来自冻结 LLM，不需要梯度
       context_embeds = self.get_llm_embeddings(context_ids)
   ```
3. **调用 ChunkEncoder** (adamem.py:179):
   ```python
   return self.chunk_encoder.encode_long_context(context_embeds, context_mask)
   ```

### 7.8 `resample` (Stage B 入口) (adamem.py:184-203)

```python
def resample(self, coarse_memory, query_ids, query_mask=None) -> ResamplerOutput:
    # coarse_memory: [B, M, D],  query_ids: [B, Lq]  →  ResamplerOutput
```

流程：获取 query embedding → 调用 resampler。

### 7.9 `forward` (完整前向传播) (adamem.py:208-270)

```python
def forward(self, context_ids, context_mask, query_ids, query_mask,
            decoder_input_ids, decoder_attention_mask, labels, coarse_memory=None):
```

**核心流程：**

```python
# Stage A (或使用缓存)
if coarse_memory is None:
    coarse_memory = self.encode_context(context_ids, context_mask)

# Stage B
resampler_out = self.resampler(coarse_memory, query_embeds)

# Projection
memory_tokens = self.projection(resampler_out.memory_tokens)  # [B, K, D_llm]

# Stage C
dec_out = self.decoder_interface(
    llm=self.llm, memory_tokens=memory_tokens,
    decoder_input_ids=decoder_input_ids, labels=labels, ...
)
```

**`coarse_memory` 参数** 的设计允许训练时效率优化：如果同一个上下文要配多个查询，可以只计算一次 coarse_memory。

**`decoder_input_ids` vs `query_ids`：**
- Phase 1：`decoder_input_ids` 默认等于 `query_ids`（续写任务）
- Phase 2：`decoder_input_ids = [query_ids; answer_ids]`（teacher forcing）

### 7.10 `generate` (推理生成) (adamem.py:272-352)

```python
@torch.no_grad()
def generate(self, context_ids, ..., max_new_tokens=256, **generate_kwargs):
```

**两种路径：**

**PrefixKV 路径** (adamem.py:305-327):
```python
past_key_values = self.decoder_interface._build_past_key_values(memory_tokens, num_llm_layers)
return self.llm.generate(input_ids=decoder_input_ids, past_key_values=past_key_values, ...)
```

**SoftPrefix 路径** (adamem.py:329-352):
```python
decoder_embeds = self.get_llm_embeddings(decoder_input_ids)
prefix_embeds = torch.cat([memory_tokens, decoder_embeds], dim=1)
return self.llm.generate(inputs_embeds=prefix_embeds, attention_mask=attn_mask, ...)
```

两种路径的区别在于记忆注入方式，但最终都调用 HuggingFace 的 `generate` 方法完成自回归生成。

### 7.11 `trainable_parameters` / `num_trainable_params` / `num_total_params` (adamem.py:354-365)

```python
def trainable_parameters(self):
    params = []
    for module in [self.chunk_encoder, self.resampler, self.projection, self.decoder_interface]:
        params.extend(p for p in module.parameters() if p.requires_grad)
    return params
```

只返回可训练参数（不包括冻结的 LLM）。用于优化器构建。

---

## 8. 损失函数 (training/losses.py)

> 源码: `adamem/training/losses.py`

AdaMem 的多阶段训练使用不同的损失组合。

### Phase 1 损失

#### 8.1 `ContinuationLoss` (losses.py:17-54)

```python
class ContinuationLoss(nn.Module):
    def forward(self, logits, labels) -> torch.Tensor:
        # 标准的 next-token 交叉熵
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        return F.cross_entropy(shift_logits.view(-1, V), shift_labels.view(-1), ignore_index=-100)
```

**关键细节：**
- **Shift 操作**: `logits[i]` 预测 `labels[i+1]`（标准语言模型做法）
- `ignore_index=-100` 使得记忆前缀和查询位置不参与损失计算
- **用途**: Phase 1 的主损失，模型需要能从压缩记忆中续写文本

#### 8.2 `TeacherDistillLoss` (losses.py:57-114)

```python
class TeacherDistillLoss(nn.Module):
    def __init__(self, temperature=2.0, ignore_index=-100):
```

**KL 散度蒸馏损失：** 让记忆压缩后的模型（student）的输出分布逼近全上下文模型（teacher）的输出分布。

**核心逻辑：**
```python
T = self.temperature
teacher_log_probs = F.log_softmax(teacher_logits / T, dim=-1)
student_log_probs = F.log_softmax(student_logits / T, dim=-1)
kl = F.kl_div(student_log_probs, teacher_log_probs, log_target=True, reduction="none")
kl = kl.sum(dim=-1)  # 对词汇维度求和 → [B, L]

# Mask + 平均
if labels is not None:
    mask = labels != self.ignore_index
    kl = kl * mask.float()
    kl = kl.sum() / mask.sum().clamp(min=1)

return kl * (T ** 2)  # 梯度缩放
```

**温度缩放 T^2 的原因：** KL 散度对温度参数 T 的梯度量级与 T^2 成反比。乘以 T^2 使得蒸馏损失的梯度与交叉熵损失的梯度在同一量级，方便用同一个权重 alpha 平衡两个损失。

### Phase 2 损失

#### 8.3 `AnswerNLLLoss` (losses.py:122-156)

功能上与 `ContinuationLoss` 相同，但语义上区分：只在答案 token 上计算 NLL。labels 中非答案位置全是 -100。

#### 8.4 `ContrastiveLoss` (losses.py:159-209)

```python
class ContrastiveLoss(nn.Module):
    def __init__(self, temperature=0.07):
```

**InfoNCE 对比损失：** 训练 resampler 的交叉注意力权重，使其集中在包含答案的 chunk 上。

**核心逻辑：**
```python
# 对 K 个 slot 的注意力取平均 → 每个记忆位置的得分
scores = cross_attn_weights.mean(dim=1) / self.temperature  # [B, M]

# 数值稳定处理
scores = scores - scores.max(dim=-1, keepdim=True).values.detach()

# 分母: log-sum-exp over 所有位置
log_sum_exp = torch.logsumexp(scores, dim=-1)  # [B]

# 分子: 正样本的平均得分
pos_scores = (scores * positive_mask_f).sum(dim=-1) / n_pos  # [B]

# InfoNCE = log(sum_exp) - mean(pos_scores)
loss = log_sum_exp - pos_scores
```

**直觉：** 鼓励模型"关注正确的位置"。正样本是包含答案的 chunk，负样本是其他所有 chunk。对比损失推动注意力权重向正样本集中。

#### 8.5 `DiversityLoss` (losses.py:212-257)

```python
class DiversityLoss(nn.Module):
    def forward(self, cross_attn_weights) -> torch.Tensor:
```

**Slot 间去相关损失：** 防止不同的潜在 slot 关注相同的记忆区域。

**核心逻辑：**
```python
# 归一化为单位向量
w_norm = F.normalize(cross_attn_weights, p=2, dim=-1)  # [B, K, M]

# 两两余弦相似度
sim = torch.bmm(w_norm, w_norm.transpose(1, 2))  # [B, K, K]

# 排除对角线（自身相似度恒为1）
mask = ~torch.eye(K, dtype=torch.bool, device=...)

# 最小化非对角元素的平均值
return sim[:, mask].mean()
```

**为什么不用熵最大化？**
- 熵最大化会与对比损失冲突：对比损失希望注意力集中（低熵），而熵最大化希望分散（高熵）
- DiversityLoss 只推动**不同 slot 之间**去相关，不影响单个 slot 内部的集中度

### 8.6 `PhaseLoss` (复合损失调度器) (losses.py:265-374)

```python
class PhaseLoss(nn.Module):
    def __init__(self, phase, alpha=0.5, beta=0.1, gamma=0.01, ...):
```

**Phase 1:** `total = L_continuation + alpha * L_distill`
**Phase 2/3:** `total = L_answer + beta * L_contrastive + gamma * L_diversity`

#### `forward` (losses.py:316-374)

```python
def forward(self, logits, labels, teacher_logits=None, cross_attn_weights=None, positive_mask=None):
```

根据 phase 选择不同的损失组合。返回 `PhaseLossOutput`，包含 `total` 和各组件损失的分解（方便 W&B 日志记录）。

---

## 9. 训练器 (training/trainer.py)

> 源码: `adamem/training/trainer.py`

### 9.1 `_build_cosine_schedule` (trainer.py:37-52)

```python
def _build_cosine_schedule(optimizer, warmup_steps, max_steps) -> LambdaLR:
    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return current_step / max(1, warmup_steps)  # 线性 warmup
        progress = (current_step - warmup_steps) / max(1, max_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))  # 余弦衰减到 0
    return LambdaLR(optimizer, lr_lambda)
```

标准的 warmup + cosine decay 学习率调度。

### 9.2 `AdaMemTrainer.__init__` (trainer.py:75-106)

```python
class AdaMemTrainer:
    def __init__(self, model, config, accelerator=None):
```

初始化 Accelerator（处理分布式训练、混合精度、梯度累积），如果没有传入则自动创建。

### 9.3 Helper 方法 (trainer.py:108-198)

#### `_phase_cfg(phase)` (trainer.py:112-120)
根据 phase 数字返回对应的配置对象。

#### `_build_optimizer(phase)` (trainer.py:122-163)
**Phase 3 特殊处理：** encoder 和 decoder 使用不同学习率：
```python
param_groups = [
    {"params": encoder_params, "lr": pcfg.lr_encoder},
    {"params": decoder_params, "lr": pcfg.lr_decoder},
]
```

#### `_build_loss(phase)` (trainer.py:165-176)
根据 phase 构建 PhaseLoss 实例。

#### `_configure_model_for_phase(phase)` (trainer.py:178-194)
Phase 1/2: 冻结 LLM
Phase 3: 先冻结全部，再解冻顶部 N 层

### 9.4 `train` (主训练循环) (trainer.py:228-418)

```python
def train(self, phase, dataset, eval_dataset=None, dataloader_kwargs=None, resume_from=None):
```

**完整流程：**

1. **配置模型** (trainer.py:255): 冻结/解冻参数
2. **构建优化器 + 调度器 + 损失** (trainer.py:258-262)
3. **构建 DataLoader** (trainer.py:265-279)
4. **Accelerate prepare** (trainer.py:282-288): 包装模型、优化器、数据加载器
5. **恢复 checkpoint** (trainer.py:291-294): 如果有的话
6. **初始化 W&B** (trainer.py:297)
7. **训练循环** (trainer.py:321-402):
   ```python
   while self.global_step < max_steps:
       for batch in train_loader:
           with self.accelerator.accumulate(self.model):
               loss_out = self._training_step(batch, loss_fn, phase)
               self.accelerator.backward(loss_out.total)
               self.accelerator.clip_grad_norm_(...)
               optimizer.step()
               scheduler.step()
               optimizer.zero_grad()
           self.global_step += 1
           # 定期: 日志 / 验证 / checkpoint
   ```
8. **最终 checkpoint** (trainer.py:405-408)

### 9.5 `_training_step` (trainer.py:424-467)

```python
def _training_step(self, batch, loss_fn, phase) -> PhaseLossOutput:
```

**关键细节——strip memory prefix** (trainer.py:457-458):
```python
K = out.memory_tokens.shape[1]
logits = out.logits[:, K:, :]  # 去掉记忆前缀位置的 logits
```
`out.logits` 的形状是 `[B, K + Ld, V]`（包含记忆前缀位置的预测），但 `batch["labels"]` 只对应 decoder prompt 部分 `[B, Ld]`，所以需要切掉前 K 个位置。

### 9.6 `evaluate` / `_run_evaluation` (trainer.py:473-588)

与 training step 类似，但使用 `@torch.no_grad()` 装饰，不计算梯度。收集所有 batch 的损失取平均。

### 9.7 Checkpoint 方法 (trainer.py:594-639)

#### `save_checkpoint(path)` (trainer.py:594-617)
使用 `accelerator.save_state()` 保存模型+优化器+调度器+RNG 状态。额外保存 `trainer_meta.pt` 包含 `global_step` 和 `phase`。

#### `load_checkpoint(path)` (trainer.py:619-639)
使用 `accelerator.load_state()` 恢复，并从 `trainer_meta.pt` 恢复 step 计数。

---

## 10. 数据管线

### 10.1 Phase 1 预训练数据

> 源码: `adamem/data/pretraining.py`

#### `PretrainingDataset` (pretraining.py:14-150)

```python
class PretrainingDataset(IterableDataset):
```

**流式数据集**，从 HuggingFace 的大规模语料（如 FineWeb）中流式读取长文本。

##### `_load_streaming_dataset` (pretraining.py:66-78)
```python
ds = load_dataset("HuggingFaceFW/fineweb", name="sample-10BT", split="train", streaming=True)
ds = ds.shuffle(seed=self.seed, buffer_size=10_000)
```
- 流式加载，不需要全部下载到内存
- Buffer shuffle 在流中保持随机性

##### `_process_text(text)` (pretraining.py:80-132)

**核心处理流程：**

```
长文本 → tokenize → [context | continuation]
                         ↓            ↓
              chunk_token_ids    query_ids + labels
```

1. **Tokenize**: `token_ids = tokenizer.encode(text, add_special_tokens=False)`
2. **长度检查**: 太短的文档跳过（需要至少 1 chunk + 一些续写）
3. **截断**: 最多保留 `max_context_len + max_query_len` 个 token
4. **切分**: `split_point = len(token_ids) - max_query_len`
   - 前面部分是 context（被分块编码）
   - 后面部分是 continuation（作为查询和预测目标）
5. **分块 context**: 调用 `chunk_token_ids`
6. **构建 labels**: 直接复制 continuation，ContinuationLoss 内部处理 shift

##### `__iter__` (pretraining.py:134-150)
从流式数据集中读取文本，调用 `_process_text`，跳过太短的文档。

#### `pretraining_collate_fn` (pretraining.py:153-204)

**功能：** 将一个 batch 的样本 pad 到统一大小。

**难点：** 不同样本的 chunk 数量 N 和查询长度 Lq 不同，需要：
- Context: pad N 维度到 `max_n_chunks`，补全 padding chunk
- Query/Labels: pad 到 `max_query_len`，labels 用 -100 填充

### 10.2 Phase 2 任务数据

> 源码: `adamem/data/task_data.py`

#### 格式注册表 (task_data.py:17-43)

与 resampler 类似的注册表模式：

```python
_FORMAT_REGISTRY: dict[str, Callable] = {}

@register_format("longbench")
def parse_longbench(example): ...
```

**内置 4 种格式解析器：**

##### `parse_longbench` (task_data.py:49-61)
LongBench 格式：字段为 `context`, `input`, `answers`（list）

##### `parse_qa_generic` (task_data.py:64-92)
通用 QA 格式：自动检测 `context/passage/document`、`question/input/query`、`answer/output/response` 等字段名变体

##### `parse_hotpot_qa` (task_data.py:95-113)
HotpotQA 格式：context 是 `(title, sentences)` 对的列表，需要拼接

##### `parse_narrativeqa` (task_data.py:116-135)
NarrativeQA 格式：使用 `document.summary.text` 作为 context

#### `detect_format` (task_data.py:148-157)
自动检测数据集名称对应的格式解析器，未知数据集 fallback 到 `qa_generic`。

#### `find_answer_chunk_indices` (task_data.py:163-211)

**功能：** 找出哪些 context chunk 包含答案 token 的子序列（用于对比损失的正样本标注）。

```python
def find_answer_chunk_indices(context_ids, answer_ids) -> list[int]:
```

**算法：向量化的滑动窗口匹配**

```python
# 自适应最小匹配长度
min_match_len = min(max(3, answer_len // 4), answer_len)

# 展开为滑动窗口
chunk_windows = context_ids.unfold(1, min_match_len, 1)   # [N, W, L]
answer_ngrams = answer_t.unfold(0, min_match_len, 1)       # [A, L]

# 逐 chunk 检查是否存在匹配的 n-gram
for chunk_idx in range(N):
    windows = chunk_windows[chunk_idx]  # [W, L]
    if (windows.unsqueeze(1) == answer_ngrams.unsqueeze(0)).all(dim=-1).any():
        matching_chunks.append(chunk_idx)
```

**设计思路：**
- 不要求完整答案出现在一个 chunk 中（答案可能跨 chunk）
- 使用 n-gram 匹配，`min_match_len` 自适应（至少 3 token，最多答案全长的 1/4）
- `unfold` + 广播比较实现向量化，比逐元素循环快很多

#### `TaskDataset` (task_data.py:217-396)

```python
class TaskDataset(Dataset):
```

**非流式数据集**（Phase 2 数据集通常不太大，需要随机访问）。

##### `__init__` (task_data.py:236-271)
加载数据集，解析格式，预处理。

##### `_load_dataset` (task_data.py:273-329)
从 HuggingFace 加载数据集，支持 split fallback（如果 `test` 不存在，尝试 `validation`）。

##### `__getitem__` (task_data.py:334-396)

**核心处理流程：**

```python
# 1. Tokenize + chunk context
context_ids, context_mask = chunk_token_ids(context_token_ids, ...)

# 2. Tokenize question → query
query_ids = torch.tensor(query_token_ids)

# 3. 构建 decoder 输入 = [query; answer]  (teacher forcing)
decoder_input_ids = torch.tensor(query_token_ids + answer_token_ids)

# 4. 构建 labels: query 位置 = -100, answer 位置 = answer_token_ids
labels = torch.full((...), fill_value=-100)
labels[len(query_token_ids):] = torch.tensor(answer_token_ids)

# 5. 找答案 chunk 索引 (对比损失)
answer_chunk_idx = find_answer_chunk_indices(context_ids, answer_token_ids)
```

**labels 的设计：** 只在答案 token 上计算损失（query 部分用 -100 mask 掉）。

#### `build_task_collate_fn(summary_per_chunk)` (task_data.py:399-486)

构建 collate 函数的工厂，**关键在于 positive_mask 的构建**。

```python
def task_collate_fn(batch):
    M = max_n_chunks * S  # 总记忆 slot 数
    positive_mask = torch.zeros(B, M, dtype=torch.float)

    for i, sample in enumerate(batch):
        for ci in sample["answer_chunk_idx"]:
            slot_start = ci * S
            slot_end = min(slot_start + S, M)
            positive_mask[i, slot_start:slot_end] = 1.0
```

**从 chunk 索引到 memory slot 的映射：** 每个 chunk 在 ChunkEncoder 中产生 S 个 summary state（memory slot），所以 chunk `ci` 对应 slot `ci*S` 到 `ci*S + S - 1`。

---

## 11. 评测系统

### 11.1 评测指标

> 源码: `adamem/evaluation/metrics.py`

#### `normalize_answer(s)` (metrics.py:11-19)
标准 QA 答案归一化：小写 → 去冠词 → 去标点 → 合并空格。

#### `compute_f1(prediction, reference)` (metrics.py:23-44)
**Token 级 F1：**
```python
common = Counter(pred_tokens) & Counter(ref_tokens)  # 交集
precision = num_common / len(pred_tokens)
recall = num_common / len(ref_tokens)
f1 = 2 * precision * recall / (precision + recall)
```

#### `compute_em(prediction, reference)` (metrics.py:47-53)
完全匹配：归一化后严格相等则为 1，否则为 0。

#### `compute_rouge(prediction, reference)` (metrics.py:56-81)
ROUGE-1/2/L F-measure，依赖 `rouge_score` 库。

#### `EvalMetrics` (metrics.py:84-155)
**累积器类：** 收集所有 (prediction, reference) 对，调用 `compute()` 时一次性算出宏平均 F1、EM、ROUGE。

### 11.2 Benchmark 运行器

> 源码: `adamem/evaluation/benchmarks.py`

#### `BenchmarkConfig` (benchmarks.py:19-33)
每个 benchmark 的配置：数据集名、字段映射、评测指标列表、最大生成长度等。

#### `BENCHMARK_REGISTRY` (benchmarks.py:35-65)
预注册的 3 个 benchmark：
- **longbench**: THUDM/LongBench (qasper subset)，metrics = F1 + EM + ROUGE
- **hotpotqa**: HotpotQA (distractor)，metrics = F1 + EM
- **narrativeqa**: NarrativeQA，metrics = F1 + ROUGE

#### `_load_benchmark_data(config, split, max_samples)` (benchmarks.py:76-144)
从 HuggingFace 加载 benchmark 数据，统一为 `{context, question, answer}` 格式。

#### `_extract_field(item, field_path)` (benchmarks.py:147-156)
支持点号分隔的嵌套字段路径（如 `"document.summary.text"`）。

#### `BenchmarkRunner.run` (benchmarks.py:183-292)

```python
def run(self, benchmark_name, split="test", max_samples=None, ...):
```

**流程：**
1. 加载 benchmark 数据
2. 逐样本：tokenize → `model.generate()` → decode → 收集
3. 调用 `EvalMetrics.compute()` 汇总指标
4. 按 `metrics_list` 过滤，返回结果字典

---

## 12. 工具函数 (utils/)

> 源码: `adamem/utils/misc.py`, `adamem/utils/checkpoints.py`

### `seed_everything(seed)` (misc.py:12-35)
设置 Python、NumPy、PyTorch 的随机种子，启用确定性算法。

### `count_parameters(model)` (misc.py:38-47)
统计可训练/总参数数，返回格式化字符串如 `"Trainable: 12.5M / Total: 500.3M"`。

### `get_device()` (misc.py:50-60)
设备自动检测：CUDA > MPS > CPU。

### `format_number(n)` (misc.py:63-83)
大数格式化：`1_500_000_000` → `"1.5B"`。

### `checkpoint_sort_key(path)` (checkpoints.py:12-16)
从目录名中提取步数，用于排序 checkpoint 目录。

### `resolve_checkpoint_path(path)` (checkpoints.py:19-54)
智能 checkpoint 路径解析：
1. 如果是文件，直接返回
2. 如果是合法的 checkpoint 目录，直接返回
3. 优先找 `final/` 或 `best/` 子目录
4. 最后找最大步数的 `step_*` 目录

### `_is_checkpoint_dir(path)` (checkpoints.py:57-61)
通过检测标记文件（`model.pt`、`optimizer.pt` 等）判断是否是 checkpoint 目录。

---

## 13. 数据流总结：一个样本的完整旅程

以 Phase 2 为例，一个 QA 样本从输入到损失计算的全过程：

```
原始数据: {"context": "很长的文本...", "question": "某个问题?", "answer": "答案"}
          │
          ▼
[TaskDataset.__getitem__]
  ├── tokenize context → chunk_token_ids → context_ids [N, P], context_mask [N, P]
  ├── tokenize question → query_ids [Lq]
  ├── tokenize answer → decoder_input_ids [Ld] = [query; answer]
  ├── labels [Ld] = [-100...(-100)(query位置), answer_token_ids(答案位置)]
  └── find_answer_chunk_indices → answer_chunk_idx [list of int]
          │
          ▼
[task_collate_fn] — batch 化 + padding + 构建 positive_mask [B, M]
          │
          ▼
[AdaMem.forward]
  │
  ├── Stage A: encode_context(context_ids)
  │     ├── get_llm_embeddings(context_ids) → [B, N*P, D_llm]
  │     └── chunk_encoder.encode_long_context → coarse_memory [B, M, D]
  │            ├── pad 到 P 的倍数
  │            ├── reshape → [B, N, P, D]
  │            ├── prepend summary_tokens → [B, N, S+P, D]
  │            ├── + pos_embed
  │            ├── TransformerEncoder
  │            └── 取前 S 个位置 → [B, N*S, D] = [B, M, D]
  │
  ├── Stage B: resampler(coarse_memory, query_embeds)
  │     ├── 注意力池化 query → q_pool [B, D]
  │     └── 逐层:
  │           ├── FiLM(q_pool) → gamma, beta → z = z * (1+gamma) + beta
  │           ├── Self-attn(z, z, z)
  │           ├── Cross-attn(z, coarse_memory, coarse_memory) → attn_weights [B, K, M]
  │           └── FFN(z)
  │     → memory_tokens [B, K, D], cross_attn_weights [B, K, M]
  │
  ├── Projection: projection(memory_tokens) → [B, K, D_llm]
  │
  └── Stage C: decoder_interface(llm, memory_tokens, decoder_input_ids, labels)
        ├── decoder_embeds = LLM.embed(decoder_input_ids)
        ├── inputs_embeds = [memory_tokens ; decoder_embeds]  → [B, K+Ld, D_llm]
        ├── labels = [-100 × K ; original_labels]  → [B, K+Ld]
        └── LLM(inputs_embeds, labels) → logits [B, K+Ld, V], loss
          │
          ▼
[_training_step]
  ├── logits = out.logits[:, K:, :]  # strip memory prefix → [B, Ld, V]
  └── PhaseLoss.forward(logits, labels, cross_attn_weights, positive_mask)
        ├── L_answer = AnswerNLLLoss(logits, labels)         # 只算答案位置的 NLL
        ├── L_contrastive = ContrastiveLoss(attn_weights, positive_mask)  # 注意力集中到答案 chunk
        ├── L_diversity = DiversityLoss(attn_weights)         # slot 间去相关
        └── total = L_answer + 0.1 * L_contrastive + 0.01 * L_diversity
          │
          ▼
[backward + optimizer.step]
```

**压缩比计算示例：**
- 原始上下文: 4096 tokens
- Chunks: N = 4096/256 = 16 chunks
- Coarse memory: M = 16 × 2 = 32 vectors
- 最终记忆: K = 32 tokens
- 压缩比: 4096 / 32 = **128x**

---

---

## 14. 设计哲学总结

| 设计选择 | 为什么这么做 |
|---------|-------------|
| 两阶段压缩（chunk→coarse→memory） | coarse memory 与 query 无关，可跨 query 缓存；resampler 轻量级，在线运行 |
| FiLM conditioning（而非 cross-attn to query） | 比在每层都 attend 到完整 query 更轻量，只需一个 pooled vector |
| Attention pooling 替代 mean pooling | 学习哪些 query token 最重要，对多跳问题至关重要 |
| 位置编码在 chunk 内 | summary token 和 content token 需要可区分；不同 chunk 间不需要位置信息（独立处理） |
| 对比损失用 cross-attn 权重 | 不需要额外的 retrieval head；resampler 的 attention 天然反映了它在"看"哪些 memory |
| Slot 去相关（余弦相似度）而非 slot 内高熵 | 和对比损失兼容——允许单个 slot 集中在 answer chunk 上，但不同 slot 不能都看同一个位置 |
| 冻住 LLM + 只训练 ~20M 参数 | LLM 是 0.5B-7B 参数，训练不起；只训练 encoder+resampler+projection，高效 |

---

## 15. 学术谱系：CLIP → Flamingo → BLIP-2 → AdaMem

```
CLIP (对比学习范式: 两个模态在共享空间对齐)
  ↓
Flamingo (frozen vision encoder → cross-attn → frozen LLM)
  ↓
BLIP-2 (learnable queries + Q-Former → frozen LLM)
  ↓
AdaMem (BLIP-2 for long-text + FiLM query-adaptive + two-stage caching)
```

### 与 BLIP-2 的精确对应

AdaMem 的架构几乎就是 BLIP-2 的 **"长文本版"**：

```
BLIP-2:   Frozen ViT → Q-Former(learnable queries ⊗ image features) → Frozen LLM
AdaMem:   Frozen LLM embed → ChunkEncoder → Resampler(learnable queries ⊗ coarse memory) → Frozen LLM
```

| | BLIP-2 Q-Former | AdaMem Resampler |
|---|---|---|
| 可学习 queries | 32 个 learnable query tokens | 32 个 latent queries (K=32) |
| Cross-attention | queries attend to image patches | queries attend to coarse memory |
| 输出 | 固定数量的 soft tokens 喂给 LLM | 固定 K 个 memory tokens 喂给 LLM |
| 冻住什么 | ViT + LLM 都冻住 | LLM 冻住 |
| Projection | Linear 映射到 LLM 维度 | MLP 映射到 LLM 维度 |
| Decoder 接口 | Soft prefix | Soft prefix（主）/ Prefix-KV（备） |

连 BLIP-2 论文里 Q-Former 的 "self-attention among queries → cross-attention to features → FFN" 层结构，都和 AdaMem 的 Resampler 一模一样。

### AdaMem 相对于 BLIP-2 的三个创新

**1. Query-Adaptive（FiLM conditioning）**

BLIP-2 的 Q-Former 是 query-agnostic 的——同一张图片无论问什么问题，输出的 soft tokens 都一样。AdaMem 通过 FiLM 让不同的 query 激活不同的 latent：

```python
# BLIP-2: z 只从 image features 提取信息
z = cross_attn(z, image_features)

# AdaMem: z 先被 query 调制，再从 memory 提取信息
gamma, beta = film(q_pool)
z = z * (1 + gamma) + beta     # ← query 影响"提取什么"
z = cross_attn(z, coarse_memory)
```

核心假设：对于长文档，不同的问题需要从同一篇文档中提取不同的信息子集。

**2. 两阶段压缩（可缓存）**

BLIP-2 直接从 ViT features → Q-Former。AdaMem 多了一个 ChunkEncoder 阶段：

```
BLIP-2:  ViT features [196, D] → Q-Former → [32, D]
AdaMem:  Context [L, D] → ChunkEncoder → [M, D] → Resampler → [32, D]
                                          ↑
                                    可缓存，query-independent
```

Stage A 的 coarse memory 是 query-independent 的，一篇文档只需编码一次，不同 query 复用。

**3. 对比损失的目标不同**

- **CLIP**: 拉近匹配的 (image, text) 对，推远不匹配的
- **BLIP-2**: 有 ITC + ITM + LM loss
- **AdaMem**: 对比损失直接作用在 cross-attention 权重上——不需要额外的 retrieval head，resampler 内部的注意力分布就是监督信号

---

> 文档生成时间: 2026-03-13
> 基于 AdaMem v0.1.0 代码库
