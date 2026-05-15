# AdaMem Design Notes & Critical Thinking

## Architecture Family Tree

```
CLIP (contrastive alignment of two modalities)
  ↓
Flamingo (frozen vision encoder → cross-attn → frozen LLM)
  ↓
BLIP-2 (learnable queries + Q-Former → frozen LLM)
  ↓
AdaMem (BLIP-2 for long-text, + FiLM conditioning + two-stage caching)
```

---

## Comparison with CLIP

| | CLIP | AdaMem |
|---|---|---|
| **Two "modalities"** | Image ↔ Text | Long document ↔ Short query |
| **Contrastive learning** | Image-text InfoNCE | Cross-attn weights InfoNCE |
| **Independent encoding** | Image encoder & text encoder separate | ChunkEncoder (context) & LLM embedding (query) separate |
| **Alignment objective** | Pull matching image-text pairs together | Concentrate attention on answer-containing chunks |

Core idea in common: **two asymmetric information sources, aligned in a shared space via contrastive learning**.

---

## Comparison with BLIP-2 (closer ancestor)

AdaMem's architecture is essentially a "long-text version" of BLIP-2:

```
BLIP-2:   Frozen ViT → Q-Former(learnable queries ⊗ image features) → Frozen LLM
AdaMem:   Frozen LLM embed → ChunkEncoder → Resampler(learnable queries ⊗ coarse memory) → Frozen LLM
```

| | BLIP-2 Q-Former | AdaMem Resampler |
|---|---|---|
| **Learnable queries** | 32 learnable query tokens | 32 latent queries (K=32) |
| **Cross-attention** | Queries attend to image patches | Queries attend to coarse memory |
| **Output** | Fixed number of soft tokens for LLM | Fixed K memory tokens for LLM |
| **What's frozen** | ViT + LLM both frozen | LLM frozen |
| **Projection** | Linear to LLM dim | MLP to LLM dim |
| **Decoder interface** | Soft prefix | Soft prefix (primary) / Prefix-KV (alt) |
| **Layer structure** | Self-attn → Cross-attn → FFN | FiLM → Self-attn → Cross-attn → FFN |

---

## What AdaMem adds beyond BLIP-2

### 1. Query-Adaptive via FiLM conditioning

BLIP-2's Q-Former is query-agnostic — same image always produces the same soft tokens regardless of the question. AdaMem uses FiLM so different queries activate different latents:

```python
# BLIP-2: z only extracts from image features
z = cross_attn(z, image_features)

# AdaMem: z is first modulated by query, then extracts from memory
gamma, beta = film(q_pool)
z = z * (1 + gamma) + beta     # ← query influences "what to extract"
z = cross_attn(z, coarse_memory)
```

**Core hypothesis**: for long documents, different questions need different information subsets from the same document.

### 2. Two-stage compression (cacheable)

BLIP-2 goes directly from ViT features → Q-Former. AdaMem adds a ChunkEncoder stage:

```
BLIP-2:  ViT features [196, D] → Q-Former → [32, D]
AdaMem:  Context [L, D] → ChunkEncoder → [M, D] → Resampler → [32, D]
                                          ↑
                                    cacheable, query-independent
```

Stage A coarse memory is query-independent — encode a document once, reuse for multiple queries.

### 3. Contrastive loss on attention weights

- **CLIP**: Pull matching (image, text) pairs together, push non-matching apart
- **BLIP-2**: ITC + ITM + LM loss
- **AdaMem**: Contrastive loss directly on **cross-attention weights** — no extra retrieval head needed, the resampler's internal attention distribution is the supervision signal

### One-line summary

> AdaMem = BLIP-2's architectural skeleton + CLIP's contrastive learning paradigm + long-text two-stage caching + FiLM query-adaptive innovation

---

## Critical Thinking (TODO: revisit after experiments)

### Potential weaknesses to investigate

1. **FiLM might be too weak a conditioning mechanism.**
   Mean-pooled query → linear → (γ, β) is a very compressed representation of the query. For complex multi-hop questions, the query's full structure matters. Consider: letting latent queries cross-attend to the full query sequence (like Flamingo's gated cross-attention) instead of/in addition to FiLM. The attention pooling helps, but it's still a single vector.

2. **Chunk independence in Stage A may lose cross-chunk patterns.**
   Each chunk is encoded independently — the summary tokens of chunk 3 cannot see chunk 4. For tasks requiring reasoning across distant paragraphs (e.g., multi-hop QA), this is a limitation. The resampler's cross-attention can partially recover cross-chunk relationships, but only through the compressed S-dimensional bottleneck per chunk. Consider: adding a lightweight cross-chunk attention layer after per-chunk encoding, or using sliding-window overlap between chunks.

3. **Fixed K budget may be suboptimal.**
   K=32 for all documents regardless of length or complexity. A 500-token document and a 50,000-token document both get compressed to 32 tokens. Consider: adaptive K selection based on document length or information density (similar to NaFlex's variable-length tokens). Or a budget controller that learns to allocate more slots when needed.

4. **The contrastive loss assumes answer appears verbatim in context.**
   `find_answer_chunk_indices` does token-level substring matching. For abstractive QA (answer is a paraphrase, not a direct quote), there may be zero positive chunks → contrastive loss is effectively disabled. Need to verify what fraction of training samples have valid positives on each benchmark. Consider: semantic similarity fallback, or BM25-style soft matching.

5. **Is teacher distillation (Phase 1) actually needed?**
   The continuation loss alone teaches the model to compress context for next-token prediction. Adding KL distillation against the full-context teacher adds complexity and requires running the teacher LLM during training (expensive). The ablation should compare: continuation-only vs. continuation+distillation. If the gap is small, dropping distillation simplifies the pipeline significantly.

6. **Resampler depth (2 layers) may be insufficient.**
   BLIP-2's Q-Former uses more layers. With only 2 layers of cross-attention, the resampler has limited capacity to perform complex information retrieval from coarse memory. Consider: 4-6 layers, or a deeper resampler with parameter sharing (same weights across layers, iterated).

7. **No positional information across chunks in the resampler.**
   The coarse memory `[M, D]` is a flat sequence where position 0 and position M-1 are treated identically. The resampler has no way to know that memory slot 0 comes from the beginning of the document and slot M-1 comes from the end. This might matter for tasks requiring temporal/sequential reasoning. Consider: adding chunk-level positional embeddings to coarse memory before resampling.

8. **PrefixKV interface is untested.**
   Declared but never benchmarked. It might outperform soft prefix for certain model architectures (especially those with GQA where the KV injection pattern differs). Need to either test it or remove it to reduce maintenance burden.

### Key ablation experiments to run

| Experiment | Variable | Hypothesis |
|---|---|---|
| **H1: FiLM matters** | film vs. cross_attn_only | FiLM gives >3% F1 gain on multi-hop QA |
| **H2: Two-stage helps** | two-stage vs. direct resampling from raw embeddings | Coarse memory improves efficiency without hurting quality |
| **H3: Contrastive loss helps** | β=0.1 vs. β=0 | Contrastive supervision improves answer localization |
| **H4: Diversity loss helps** | γ=0.01 vs. γ=0 | Slot decorrelation prevents degenerate attention patterns |
| **H5: K sensitivity** | K ∈ {8, 16, 32, 64} | Diminishing returns beyond K=32 |
| **H6: S sensitivity** | S ∈ {1, 2, 4} | S=2 is the sweet spot between compression and retention |
| **H7: Distillation value** | α=0.5 vs. α=0 | Teacher distillation measurably improves Phase 1 |
| **H8: Position embeddings** | with vs. without pos_embed in ChunkEncoder | Position info matters for chunk-internal structure |
| **H9: Attention pooling** | attention pool vs. mean pool for query | Attention pooling helps on multi-hop questions |

### Comparison baselines to implement

1. **Full-context LLM** (upper bound): Feed entire context directly to LLM (truncate if needed)
2. **Truncation baseline**: Take first/last N tokens, ignore the rest
3. **RAG baseline**: BM25/dense retrieval → top-k chunks → concatenate → LLM
4. **Gist tokens** (Mu et al. 2023): Compress via fine-tuning special gist tokens
5. **AutoCompressor** (Chevalier et al. 2023): Recursive summary tokens
6. **LongLLMLingua**: Prompt compression via perplexity-based token pruning

### Future directions (if results are promising)

- **Hierarchical resampling**: Multiple levels of compression (paragraph → section → document)
- **Memory instruction tuning**: SFT on (memory, query) → answer pairs
- **Streaming/incremental updates**: Update coarse memory as new chunks arrive
- **Multi-document**: Cross-document attention in the resampler for open-domain QA
- **Speculative decoding with memory**: Use memory-compressed model as draft, full-context as verifier
