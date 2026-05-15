# AdaMem: Query-Adaptive Latent Working Memory for Long-Context Language Models

## Project Proposal (1 of 3)

**Related projects:** DiffMem (Project 2), MemRead (Project 3)
**Dependency:** None (this is the foundation)
**Downstream:** DiffMem extends the resampler; MemRead extends the decoder interface

---

## 1. Scientific Question

> Can long-context reasoning be mediated by a fixed-budget, query-adaptive latent working memory, rather than by hard retrieval or raw long-context decoding?

### Hypotheses

**H1:** On distributed evidence tasks, query-adaptive latent memory outperforms query-agnostic compression (ICAE, AutoCompressor) by a significant margin.

**H2:** Under the same downstream decoder token budget, query-adaptive latent memory outperforms top-k retrieval on tasks requiring fusion of many weak evidence pieces.

**H3:** A two-stage design with cacheable coarse memory matches or approaches the quality of per-query full-context recomputation while substantially reducing repeated-query serving cost.

---

## 2. Problem

Retrieval pipelines may struggle when many weak but jointly informative pieces of evidence must be fused under a tight top-k budget. Static compression (ICAE, gist tokens) must preserve everything because future queries are unknown, resulting in either lossy or bloated representations. Full-context attention is accurate but has O(LT) KV-cache cost during generation.

We propose **AdaMem**: a memory compiler that encodes arbitrarily long context into K fixed-budget soft memory tokens, conditioned on the current query. The decoder operates on these K tokens instead of raw long context.

**What AdaMem saves:** decoder-side context cost, generation KV-cache, and repeated-query serving cost (via cached coarse memory). **What it does not save:** the cost of processing the source context at least once into cacheable coarse memory.

---

## 3. Architecture

```
┌─────────────────────────────────────────────────────┐
│ Stage A: Chunk Encoder (OFFLINE, cacheable)         │
│                                                     │
│ Long Context C ──chunk──> [c_1, ..., c_N]           │
│ h_i = ChunkEncoder(c_i)  for each chunk             │
│ H = [h_1, ..., h_M]      coarse memory  (M = N*S)  │
│                                                     │
│ *** Store H. Reuse across multiple queries. ***     │
└─────────────────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────┐
│ Stage B: Query-Conditioned Resampler (ONLINE)       │
│                                                     │
│ Inputs: learnable latents U, query q, coarse mem H  │
│ Z = LatentResampler(U, q, H)                        │
│ Z = [z_1, ..., z_K]   K query-adaptive memory tkns  │
└─────────────────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────┐
│ Stage C: Frozen AR LLM Decoder                      │
│                                                     │
│ input_embeds = [Z_projected ; query_embeds]          │
│ y = LLM.generate(input_embeds)                      │
└─────────────────────────────────────────────────────┘
```

### A BLIP-2-Style Two-Stage Interface for Long-Context Memory

Our architecture follows the two-stage paradigm of BLIP-2. Stage A (ChunkEncoder) is analogous to the frozen image encoder: it produces query-independent, cacheable coarse representations. Stage B (LatentResampler) is analogous to Q-Former: learnable latent queries cross-attend to encoder output, conditioned on the input query, producing fixed-budget tokens for the LLM.

Unlike vision-language models where the encoder bridges a cross-modal gap (pixels to text), our memory encoder operates within the LLM's native text modality. Memory tokens are a *compiled* representation: text compressed back into text-space. We hypothesize that this derived nature may simplify alignment, since the memory encoder projects from text semantics back into text semantics, rather than bridging fundamentally different modalities.

| BLIP-2 | AdaMem | Role |
|--------|--------|------|
| Frozen ViT | ChunkEncoder | Query-independent encoder (cacheable) |
| Q-Former with learnable queries | LatentResampler with FiLM conditioning | Query-conditioned resampler |
| MLP projection to LLM | Projection layer | Embedding space alignment |
| Visual tokens | Memory tokens | Soft prefix for LLM |
| Image (raw modality) | Long context (compiled modality) | Input source |

This framing suggests that parts of the LLaVA/BLIP-2 training recipe, such as freezing the base LLM and learning a lightweight interface module first, may transfer naturally to the memory setting.

---

## 4. Module Specifications

### 4.1 ChunkEncoder

```python
class ChunkEncoder(nn.Module):
    """
    Encode each chunk independently into S summary states.
    Initialized from first few layers of base LLM (optional).
    """
    def __init__(self, d_model, n_layers=4, n_heads=8,
                 summary_per_chunk=2):
        super().__init__()
        self.S = summary_per_chunk
        # Learnable summary tokens prepended to each chunk
        self.summary_tokens = nn.Parameter(
            torch.randn(summary_per_chunk, d_model) * 0.02
        )
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads,
            dim_feedforward=d_model * 4,
            batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, n_layers)

    def forward(self, chunk_embeds):
        """
        chunk_embeds: [B, N, P, D]  (N chunks, P tokens each)
        Returns: [B, M, D]  where M = N * S
        """
        B, N, P, D = chunk_embeds.shape
        S = self.S

        # Prepend S learnable summary tokens to each chunk
        summ = self.summary_tokens[None, None].expand(B, N, S, D)
        x = torch.cat([summ, chunk_embeds], dim=2)   # [B, N, S+P, D]
        x = x.view(B * N, S + P, D)

        x = self.encoder(x)

        # Extract only summary positions
        x = x[:, :S, :]                               # [B*N, S, D]
        return x.view(B, N * S, D)                     # [B, M, D]
```

**Design choices:**
- Input: LLM embeddings of chunk token IDs (using frozen `llm.embed()`)
- This means we share the LLM's tokenizer and embedding space. The encoder is a **memory compiler on top of frozen LLM embeddings**, not an independent encoder. This simplifies training and avoids tokenizer mismatch issues.
- S=2 summary states per chunk balances compression and fidelity
- P=256 chunk size balances local context window and total chunk count

### 4.2 LatentResampler

```python
class LatentResampler(nn.Module):
    """
    Query-conditioned cross-attention resampler.
    K learnable latents attend to coarse memory, modulated by query.
    """
    def __init__(self, d_model, n_latents=32, n_layers=2, n_heads=8):
        super().__init__()
        self.latent_queries = nn.Parameter(
            torch.randn(n_latents, d_model) * 0.02
        )
        self.layers = nn.ModuleList()
        for _ in range(n_layers):
            self.layers.append(nn.ModuleDict({
                # Query conditioning via FiLM
                'film': nn.Sequential(
                    nn.Linear(d_model, d_model * 2), nn.GELU(),
                ),
                # Self-attention among latent slots
                'self_attn': nn.MultiheadAttention(
                    d_model, n_heads, batch_first=True,
                ),
                # Cross-attention: latents attend to coarse memory
                'cross_attn': nn.MultiheadAttention(
                    d_model, n_heads, batch_first=True,
                ),
                'ffn': nn.Sequential(
                    nn.Linear(d_model, d_model * 4), nn.GELU(),
                    nn.Linear(d_model * 4, d_model),
                ),
                'norm1': nn.LayerNorm(d_model),
                'norm2': nn.LayerNorm(d_model),
                'norm3': nn.LayerNorm(d_model),
            }))

    def forward(self, coarse_memory, query_emb):
        """
        coarse_memory: [B, M, D]
        query_emb: [B, Lq, D]
        Returns: memory_tokens [B, K, D], cross_attn_weights [B, K, M]
        """
        B = coarse_memory.shape[0]
        z = self.latent_queries[None].expand(B, -1, -1)
        q_pool = query_emb.mean(dim=1)  # [B, D]

        attn_weights = None
        for layer in self.layers:
            # FiLM conditioning from query
            gamma, beta = layer['film'](q_pool).chunk(2, dim=-1)
            z = z * (1 + gamma[:, None]) + beta[:, None]

            # Self-attention
            z2 = layer['norm1'](z)
            z = z + layer['self_attn'](z2, z2, z2)[0]

            # Cross-attention to coarse memory
            z2 = layer['norm2'](z)
            out, attn_weights = layer['cross_attn'](
                z2, coarse_memory, coarse_memory
            )
            z = z + out

            # FFN
            z2 = layer['norm3'](z)
            z = z + layer['ffn'](z2)

        return z, attn_weights
```

### 4.3 Decoder Interface

**Primary:** Soft prefix concatenation

```python
# Project from encoder dim to LLM dim
z_proj = self.projection(z)          # [B, K, D_llm]
prefix = torch.cat([z_proj, q_emb], dim=1)
logits = frozen_llm.forward_from_embeds(prefix)
```

**Alternative (if prefix underperforms):** Prefix-KV injection into first few LLM layers (inject Z as additional KV pairs the query tokens can attend to, without modifying LLM weights).

---

## 5. Training Recipe

### Phase 1: Memory Pretraining (freeze LLM, train encoder + resampler)

The memory module is trained to preserve information needed for continuation and teacher-matched next-token prediction, **not** to losslessly reconstruct the entire source context.

```
Objectives:
  L_continuation:
    Given Z as prefix, frozen LLM must predict next tokens
    after the compressed context. Tests if Z captures
    enough information for language modeling.

  L_teacher_distill:
    Full-context teacher LLM sees all raw tokens.
    Compressed model sees only Z tokens.
    KL(p_teacher || p_compressed) on next-token distributions.
    Forces Z to capture what the full-context model actually uses.

Total: L = L_continuation + alpha * L_teacher_distill
Data: 1-2B tokens from FineWeb or RedPajama
Note: no contrastive loss here because Phase 1 data lacks
      explicit queries and relevance labels.
```

### Phase 2: Task Fine-tuning (freeze LLM, train encoder + resampler)

```
Objectives:
  L_answer: NLL on answer tokens only (mask prefix + query positions)
  L_contrastive: for a given query, Z should be more similar to
                 relevant chunk representations than to distractor chunks.
                 Implemented as InfoNCE. Relevance signal comes from
                 answer supervision (chunks containing answer spans
                 are positives, others are negatives).
  L_diversity: encourage different latent slots to attend
               to different memory regions (entropy regularization
               on cross-attention weights)

Total: L = L_answer + beta * L_contrastive + gamma * L_diversity
Data: LongBench, HotpotQA, NarrativeQA, MuSiQue, multi-doc QA
```

### Phase 3: Optional Partial Decoder Unfreezing

```
Unfreeze top 2-4 LLM layers only.
Fine-tune with very small LR (1e-5).
Purpose: let LLM adapt to consuming soft memory prefix.
Risk: co-adaptation. Monitor validation closely.
```

---

## 6. Evaluation Design

### Benchmarks grouped by information structure:

**Group A: Distributed Semantic Fusion (AdaMem's strength)**
- Multi-doc QA (LongBench)
- Multi-hop reasoning (HotpotQA, MuSiQue)
- Long conversation memory QA
- Expected: AdaMem significantly beats RAG and static compression

**Group B: Exact Local Recall (AdaMem's weakness)**
- Needle-in-a-Haystack at various depths
- Number/date extraction from long documents
- Code span retrieval
- Expected: AdaMem underperforms retrieval. Motivates MemRead (Project 3)

**Group C: Redundancy-Heavy Global Understanding**
- Summarization (LongBench)
- Theme extraction
- Report synthesis
- Expected: AdaMem works well, high compression ratios tolerated

**Group D: Retrieval-Dominant Sparse Lookup**
- Single-chunk factoid QA
- Expected: strong RAG baselines are competitive or better

### Metrics:
- Answer quality: F1, EM, ROUGE
- Efficiency: decode-time latency, peak KV memory, tokens-per-second
- Scalability: quality degradation curve from 4K to 128K context
- Attribution analysis: which coarse chunks are most attended by the resampler, and how stable these patterns are across runs and queries

### Baselines:
1. Full-context vanilla (quality upper bound)
2. RAG top-k (BM25 + dense retriever)
3. ICAE (closest: query-agnostic soft memory)
4. LongLLMLingua (query-aware token pruning)
5. Static GPT summary as context
6. Last-N truncation

---

## 7. Novelty Boundaries

### What we claim:
- A **query-conditioned latent memory interface** for long-context AR LLMs, distinct from query-agnostic soft compression (ICAE) and query-aware token pruning (LongLLMLingua)
- A **two-stage cacheable + adaptive** pipeline that resolves the fundamental tension between precomputation and query-dependence
- We hypothesize that query-conditioned latent memory is particularly advantageous on tasks requiring distributed evidence aggregation under a fixed decoder budget

### What we do NOT claim:
- First soft-token memory (ICAE, AutoCompressor)
- First query-aware compression (LongLLMLingua, QUITO)
- First latent bottleneck for language (Perceiver, Q-Former)
- Replacement for RAG in all scenarios

### Closest prior art and differentiation:

| Work | What it shares | How we differ |
|------|---------------|---------------|
| ICAE (ICLR 2024) | Soft memory slots | Query-agnostic; no cache/refine split |
| Latent Context Compilation (arXiv 2602.21221, 2026) | Compile context to buffer tokens | Query-agnostic; LoRA-based |
| COCOM (2025) | Higher compression ratio | Query-agnostic; unfreezes decoder |
| AutoCompressor | Summary vectors as soft prompt | Query-agnostic; recurrent |
| LongLLMLingua | Query-aware compression | Token-level pruning (extractive, not generative latent) |
| Perceiver IO | Latent bottleneck cross-attention | Vision domain; no two-stage cache design |

---

## 8. Key Design Decisions and Rationale

| Decision | Choice | Why |
|----------|--------|-----|
| Encoder shares LLM tokenizer | Yes | Avoids tokenizer mismatch; simplifies alignment; reduces variables in first study |
| Chunk size P | 256 | Local context vs chunk count tradeoff |
| Summary states per chunk S | 2 | S=1 too lossy, S=4 too many coarse states |
| Latent count K | 32 (default) | ~100x compression at 4K, ~3000x at 100K |
| Decoder interface | Soft prefix (primary) | Simplest for decoder-only LLMs; LLaVA precedent |
| LLM frozen in Phase 1-2 | Yes | Prevents co-adaptation; forces encoder to learn |
| Pretraining objective | Continuation + distillation | NOT full reconstruction (too strong for small K) |

---

## 9. Hyperparameter Search Space

| Parameter | Range | Default |
|-----------|-------|---------|
| Chunk size P | {128, 256, 512} | 256 |
| Summaries per chunk S | {1, 2, 4} | 2 |
| Latent count K | {16, 32, 64, 128} | 32 |
| ChunkEncoder layers | {2, 4, 6} | 4 |
| Resampler layers | {2, 4} | 2 |
| LR (encoder modules) | {1e-4, 3e-4, 5e-4} | 3e-4 |
| LR (decoder unfreeze) | {1e-5, 3e-5} | 1e-5 |
| alpha (distill weight) | {0.1, 0.5, 1.0} | 0.5 |
| beta (contrastive weight) | {0.01, 0.1, 0.5} | 0.1 |
| gamma (diversity weight) | {0.01, 0.1} | 0.01 |
| Base LLM | Qwen2.5-{0.5B, 1.5B, 7B} | 0.5B for dev |

---

## 10. Implementation Plan

| Week | Milestone |
|------|-----------|
| 1-2 | Infrastructure: data pipeline, eval harness, Qwen2.5-0.5B setup |
| 3 | ChunkEncoder + LatentResampler implementation |
| 4 | Soft prefix interface + forward pass end-to-end |
| 5 | Phase 1 pretraining (continuation + distillation) |
| 6 | Phase 2 task fine-tuning on LongBench |
| 7 | Baseline implementations and comparisons |
| 8 | Ablation studies (K, S, P, interface choice) |
| 9 | Scale to Qwen2.5-1.5B, longer contexts |
| 10 | Paper writing |

---

## 11. Relationship to Other Projects

**DiffMem (Project 2)** replaces the deterministic LatentResampler with a diffusion-based iterative refiner. AdaMem must work first; DiffMem builds on it. AdaMem's outputs also serve as bootstrap targets for DiffMem's denoising training.

**MemRead (Project 3)** adds a selective exact-read mechanism on top of AdaMem's compressed memory, using cross-attention weights as a routing signal. This addresses AdaMem's weakness on exact recall tasks (Group B benchmarks).

---

## 12. Future Work: Toward Memory-Native LLMs

AdaMem as proposed is a post-hoc adapter: a pre-trained LLM learns to consume memory tokens through alignment training. But the BLIP-2 analogy points to a more ambitious direction: **native memory pre-training**.

### Stage 3 (beyond this paper): Memory Instruction Tuning

Construct instruction-tuning datasets where the input is `[memory_tokens; query]` instead of `[raw_context; query]`. The LLM learns to natively consume compressed memory through supervised fine-tuning on diverse tasks:
- QA over compressed documents
- Multi-turn conversation with persistent memory
- Citation and evidence attribution from memory tokens
- Abstention when memory is insufficient

This is directly analogous to LLaVA-style visual instruction tuning.

### Stage 4 (long-term): Native Memory Pre-training

Train an LLM from scratch (or continued pre-training) where a fraction of training examples use compressed memory tokens as input:
- 50% examples: standard text (next-token prediction)
- 50% examples: `[memory_tokens; query; answer]` (memory-conditioned generation)

The LLM never knows a world without compressed memory. Memory consumption becomes a first-class capability, not an adapted one.

### Memory as a Compiled Modality

Unlike vision (a fundamentally different sensory modality), memory tokens are a *derived* representation of the LLM's own native modality. We hypothesize that this may enable higher compression ratios and easier alignment than cross-modal settings. This direction would naturally support multi-document memory interleaving, persistent memory across conversation turns, and memory-native chat templates.

### Why query-conditioning remains central

A query-independent memory tower (like ViT for images) would be the cleanest "modality" story. But query-independent compression of text is already well-explored (ICAE, AutoCompressor). Our core novelty is query-conditioning. In the native pre-training setting, query-conditioning can coexist with caching: Stage A remains query-independent and cacheable; Stage B (resampler) provides per-query adaptation. This is exactly how Q-Former works in BLIP-2, and we expect this two-stage structure to remain optimal even in the native training regime.