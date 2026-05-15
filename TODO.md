# AdaMem TODO

Research proposal and architecture design: see [PROPOSAL.md](PROPOSAL.md).
Experiment execution guide: see [EXPERIMENTS.md](EXPERIMENTS.md).

---

## Status

### Done

- [x] Architecture prototype: ChunkEncoder, LatentResampler (FiLM + cross_attn_only), Projection, SoftPrefixInterface
- [x] Config system with YAML serialization (`AdaMemConfig`)
- [x] Data pipeline: `TaskDataset` with format parsers (LongBench, HotpotQA, NarrativeQA, generic QA), chunking, collation
- [x] Phase 2 teacher-forcing: `decoder_input_ids = [query; answer]`, loss on answer tokens only
- [x] Phase 1 pretrain script (`step1_pretrain.py`) with continuation + distillation losses
- [x] Phase 2 finetune script (`step2_finetune.py`) with answer + contrastive + diversity losses
- [x] Evaluation script (`step3_evaluate.py`) with Group A/B/C/D benchmarks
- [x] Unified checkpoint protocol: `final/model.pt` + `config.yaml` across all phases
- [x] Pipeline scripts: `run_all.sh`, `scripts/train.py`, `scripts/evaluate.py` (thin wrappers)
- [x] Ablation manager (`step4_ablation.py`)
- [x] Analysis and visualization (`step6_analysis.py`) — scaffold with placeholder data
- [x] 24 tests passing (smoke tests + Phase 2 integration + train-inference consistency)
- [x] HotpotQA subset unified to `distractor` across data prep, eval, baselines

### Not Done (but scaffolded)

- [ ] Phase 3 decoder unfreezing — no canonical script yet (explicit hold, not broken entry point)
- [ ] `prefix_kv` interface — declared but not end-to-end; `generate()` always uses soft-prefix
- [ ] `step6_analysis.py` figures based on real data (currently dummy batches)
- [ ] Full baseline suite (`step5_baselines.py`) — scaffold only, no real results

---

## Near-Term: Close the Fixed-K Baseline

Priority order. Each item gates the next.

### 1. Phase 1 Pilot

Run Phase 1 pretraining on real model with minimal config to validate end-to-end.

- [ ] Download Qwen2.5-0.5B, verify `setup_llm()` works
- [ ] Run Phase 1 with pilot config (~10M tokens, ~1 hour on A100)
- [ ] Verify checkpoint saves correctly to `outputs/pretrain/final/`
- [ ] Spot-check: load checkpoint into Phase 2, confirm no errors

### 2. Phase 2 Pilot

- [ ] Run Phase 2 on LongBench subset (e.g., 500 examples, 2k steps)
- [ ] Verify teacher-forcing loss decreases
- [ ] Verify checkpoint round-trip: Phase 1 ckpt -> Phase 2 -> eval

### 3. Evaluation Baseline

- [ ] Run `step3_evaluate.py` on Phase 2 checkpoint across Group A/B/C/D
- [ ] Run baselines: full-context, last-N truncation, BM25 top-k
- [ ] First real numbers for H1/H2/H3

### 4. Ablations

- [ ] K = {16, 32, 64} at fixed S=2, P=256
- [ ] S = {1, 2, 4} at fixed K=32, P=256
- [ ] Resampler type: FiLM vs cross_attn_only

### 5. Phase 3 (optional)

- [ ] Write `step3_phase3.py` for top-N-layer decoder unfreezing
- [ ] Compare Phase 2 only vs Phase 2 + Phase 3

---

## Mid-Term: Adaptive Budget Memory

Start after fixed-K baseline is stable and H1/H2/H3 have initial numbers.
See also EXPERIMENTS.md Step 7.

### 6. Interpolatable Latent Queries

Learn `latent_queries` at K_max=64, derive any K <= K_max by 1D interpolation.
(NaFlex does this for 2D position embeddings.)

- [ ] Implement `interpolate_queries(K)` in resampler
- [ ] After fixed-K Phase 1, evaluate with interpolated K' != K_train
- [ ] If quality degrades gracefully, proceed; if cliff, need budget dropout

### 7. Causal Latent Slots

Replace bidirectional self-attention in resampler with causal. Slot i attends to
slots 1..i + all coarse memory, not slots i+1..K. (DeepSeek-OCR-2 Visual Causal Flow.)

Properties if it works:
- Prefix-compatible: first K' tokens from K-run = running with K' from scratch
- Information ordering: earlier slots = gist, later = detail
- Budget truncation = trivial prefix cut

- [ ] Add `causal_self_attn` option to `ResamplerConfig`
- [ ] Train causal-slot resampler at K=32, compare quality vs bidirectional baseline
- [ ] Evaluate prefix truncation at K={8, 16, 24} without retraining
- [ ] Compare against budget dropout (random K training) with bidirectional slots

### 8. Budget Controller Network

Lightweight MLP predicts K in {8, 16, 32, 64} per query from cheap signals:
query embedding, coarse memory stats, cross-attention entropy, log context length.
Gumbel-softmax for differentiable training; argmax at inference.

- [ ] Implement `BudgetController` module
- [ ] Joint training: `L = L_answer + alpha * L_budget` where `L_budget = K / K_max`
- [ ] Report: quality vs avg-K Pareto, p95(K), latency, per-group breakdown

### 9. Content-Adaptive S

Per-chunk classifier predicts S_i in {1, 2, 4} (summary states per chunk).
Tables/code/numbers get more states; filler paragraphs get fewer.
Budget regularizer: `L_budget = lambda * max(0, avg(S) - S_target)^2`.

- [ ] Implement `S_predictor` in ChunkEncoder
- [ ] Compare against fixed S=2 at same average budget

### 10. NaFlex-Style Staged Curriculum

Concrete schedule:

| Phase | Steps | K | S | Notes |
|-------|-------|---|---|-------|
| Phase 1 | 50k | 32 fixed | 2 fixed | Reconstruction + distillation |
| Phase 2a | 8k | 32 fixed | 2 fixed | Answer + contrastive + diversity |
| Phase 2b | 2k | {8,16,32,64} uniform | 2 fixed | + budget penalty |
| Phase 2c | 2k | {8,16,32,64} | {1,2,4} predicted | + S budget regularizer |

- [ ] Implement Phase 2b K-sampling in training loop
- [ ] Implement Phase 2c S-prediction training
- [ ] Full curriculum run, compare against fixed-K-only

### 11. Two-Pass Refinement with Exact-Read Fallback

For Group B/D queries where latent compression loses critical detail:

```
Pass 1: AdaMem with K_0 tokens -> answer_0, confidence_0
If confidence_0 < threshold:
    Pass 2: top-k chunks (by cross-attn weights) as raw tokens -> answer_1
```

- [ ] Implement confidence scorer (decoder entropy / answer stability)
- [ ] Implement fallback path: identify top chunks, concatenate raw tokens
- [ ] Report: quality, avg passes, avg total tokens

---

## Long-Term Vision

### 12. Memory Instruction Tuning

SFT the LLM on `[memory_tokens; query]` -> answer for diverse tasks.
Analogous to LLaVA-style visual instruction tuning.

- [ ] Construct instruction-tuning dataset with memory-compressed inputs
- [ ] SFT experiment: does the LLM learn to consume memory tokens better?

### 13. Native Memory Pre-training

Train LLM from scratch with mixed inputs:
- 50% standard text (next-token prediction)
- 50% `[memory_tokens; query; answer]` (memory-conditioned generation)

Eliminates the "LLM was trained on text, now we feed it memory tokens" gap.

### 14. Memory as a Communication Protocol

If memory tokens become a stable interface, multiple encoders (text, vision, audio)
can all compress into the same K-token format. The decoder LLM becomes a universal
reasoner over compressed representations regardless of input modality. Long-term
convergence point with multimodal architectures like DeepSeek-OCR-2.

---

## Cross-Domain References

| Source | Key idea for AdaMem |
|--------|-------------------|
| [SigLIP2 / NaFlex](https://arxiv.org/abs/2502.14786) | Budget randomization in final training stage; interpolatable position embeddings |
| [DeepSeek-OCR](https://arxiv.org/abs/2510.18234) | Hierarchical compression (local -> compress -> global); discrete budget modes |
| [DeepSeek-OCR-2](https://arxiv.org/abs/2601.20552) | Visual Causal Flow (causal self-attn on query tokens); content-adaptive crops |
| [FlexiViT](https://arxiv.org/abs/2212.08013) | Single model supporting multiple patch sizes via randomized training |
| [NaViT](https://arxiv.org/abs/2307.06304) | Native aspect ratio processing; padding + masking within batches |

---

## Related Projects

- **DiffMem (Project 2)**: Replaces deterministic resampler with diffusion-based iterative refiner. Depends on AdaMem.
- **MemRead (Project 3)**: Adds selective exact-read mechanism using cross-attention weights as routing signal. Addresses Group B weakness.
