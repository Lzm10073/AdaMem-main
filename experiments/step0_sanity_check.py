#!/usr/bin/env python3
"""Comprehensive sanity check for the AdaMem pipeline.

Runs a series of checks with a real LLM (default: Qwen2.5-0.5B) and prints
PASS/FAIL for each.  Each check is independent -- one failure does not block
the others.

Usage:
    python experiments/step0_sanity_check.py [--model_name Qwen/Qwen2.5-0.5B] [--device auto]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from adamem.config import (
    AdaMemConfig,
    ChunkEncoderConfig,
    DecoderInterfaceConfig,
    ModelConfig,
    ProjectionConfig,
    ResamplerConfig,
)
from adamem.models.adamem import AdaMem, AdaMemOutput
from adamem.utils.misc import count_parameters, get_device, seed_everything


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _header(check_num: int, title: str) -> None:
    print(f"\n{'='*60}")
    print(f"Check {check_num}: {title}")
    print("=" * 60)


def _result(passed: bool) -> str:
    return "PASS" if passed else "FAIL"


def build_model(model_name: str) -> tuple[AdaMem, ModelConfig]:
    """Build AdaMem model with default config for the given base LLM."""
    config = ModelConfig(
        base_llm=model_name,
        d_model=896,
        d_llm=896,
        chunk_encoder=ChunkEncoderConfig(
            n_layers=2,  # Smaller for fast sanity checks
            n_heads=8,
            summary_per_chunk=2,
            chunk_size=64,  # Smaller chunks for sanity check
            dropout=0.0,
        ),
        resampler=ResamplerConfig(
            type="film",
            n_latents=8,  # Fewer latents for speed
            n_layers=2,
            n_heads=8,
            dropout=0.0,
        ),
        projection=ProjectionConfig(type="mlp"),
        decoder_interface=DecoderInterfaceConfig(type="soft_prefix"),
    )
    model = AdaMem(config)
    return model, config


# ---------------------------------------------------------------------------
# Check 1: Model Construction
# ---------------------------------------------------------------------------

def check_model_construction(model_name: str, device: torch.device) -> tuple[bool, AdaMem | None]:
    _header(1, "Model Construction")

    model, config = build_model(model_name)
    print(f"  Config: chunk_size={config.chunk_encoder.chunk_size}, "
          f"K={config.resampler.n_latents}, S={config.chunk_encoder.summary_per_chunk}")

    # Setup LLM
    dtype = torch.float32 if device.type == "cpu" else torch.bfloat16
    model.setup_llm(model_name, freeze=True, dtype=dtype)
    model = model.to(device)

    print(f"  {count_parameters(model)}")
    print(f"  Trainable AdaMem params: {model.num_trainable_params():,}")
    print(f"  Total params (incl. LLM): {model.num_total_params():,}")

    # Verify LLM is frozen
    llm_frozen = all(not p.requires_grad for p in model.llm.parameters())
    print(f"  LLM frozen: {llm_frozen}")

    # Verify trainable modules have grad-enabled params
    trainable_count = len(model.trainable_parameters())
    print(f"  Trainable parameter tensors: {trainable_count}")

    passed = llm_frozen and trainable_count > 0
    print(f"  Result: {_result(passed)}")
    return passed, model


# ---------------------------------------------------------------------------
# Check 2: Forward Pass
# ---------------------------------------------------------------------------

def check_forward_pass(model: AdaMem, device: torch.device) -> bool:
    _header(2, "Forward Pass (shape verification)")

    B, L_ctx, L_q = 2, 1024, 64
    K = model.config.resampler.n_latents

    context_ids = torch.randint(0, 1000, (B, L_ctx), device=device)
    context_mask = torch.ones(B, L_ctx, dtype=torch.bool, device=device)
    query_ids = torch.randint(0, 1000, (B, L_q), device=device)
    query_mask = torch.ones(B, L_q, dtype=torch.bool, device=device)
    labels = torch.randint(0, 1000, (B, L_q), device=device)

    with torch.no_grad():
        out: AdaMemOutput = model(
            context_ids=context_ids,
            context_mask=context_mask,
            query_ids=query_ids,
            query_mask=query_mask,
            labels=labels,
        )

    print(f"  logits shape: {out.logits.shape}")
    print(f"  coarse_memory shape: {out.coarse_memory.shape}")
    print(f"  memory_tokens shape: {out.memory_tokens.shape}")
    if out.loss is not None:
        print(f"  loss: {out.loss.item():.4f}")
    else:
        print("  loss: None")

    V = model.llm.config.vocab_size
    expected_logit_seq = K + L_q  # soft prefix + query
    checks = [
        ("logits", out.logits.shape == (B, expected_logit_seq, V)),
        ("coarse_memory dim", out.coarse_memory.dim() == 3 and out.coarse_memory.shape[0] == B),
        ("memory_tokens", out.memory_tokens.shape == (B, K, model.config.d_model)),
        ("loss scalar", out.loss is not None and out.loss.dim() == 0),
    ]

    all_pass = True
    for name, ok in checks:
        status = _result(ok)
        print(f"  {name}: {status}")
        if not ok:
            all_pass = False

    print(f"  Result: {_result(all_pass)}")
    return all_pass


# ---------------------------------------------------------------------------
# Check 3: Gradient Flow
# ---------------------------------------------------------------------------

def check_gradient_flow(model: AdaMem, device: torch.device) -> bool:
    _header(3, "Gradient Flow")

    B, L_ctx, L_q = 2, 512, 64

    context_ids = torch.randint(0, 1000, (B, L_ctx), device=device)
    context_mask = torch.ones(B, L_ctx, dtype=torch.bool, device=device)
    query_ids = torch.randint(0, 1000, (B, L_q), device=device)
    query_mask = torch.ones(B, L_q, dtype=torch.bool, device=device)
    labels = torch.randint(0, 1000, (B, L_q), device=device)

    model.zero_grad()

    out: AdaMemOutput = model(
        context_ids=context_ids,
        context_mask=context_mask,
        query_ids=query_ids,
        query_mask=query_mask,
        labels=labels,
    )

    out.loss.backward()

    trainable = model.trainable_parameters()
    no_grad = []
    zero_grad = []
    ok_count = 0

    for i, p in enumerate(trainable):
        if p.grad is None:
            no_grad.append(i)
        elif p.grad.abs().sum() == 0:
            zero_grad.append(i)
        else:
            ok_count += 1

    total = len(trainable)
    print(f"  Trainable params: {total}")
    print(f"  With nonzero grad: {ok_count}")
    print(f"  With None grad: {len(no_grad)}")
    print(f"  With zero grad: {len(zero_grad)}")

    # Also verify LLM params do NOT have gradients
    llm_grads = sum(
        1 for p in model.llm.parameters()
        if p.grad is not None and p.grad.abs().sum() > 0
    )
    print(f"  LLM params with grad (should be 0): {llm_grads}")

    passed = len(no_grad) == 0 and len(zero_grad) == 0 and llm_grads == 0
    print(f"  Result: {_result(passed)}")
    return passed


# ---------------------------------------------------------------------------
# Check 4: Single-Sample Overfit
# ---------------------------------------------------------------------------

def check_overfit(model: AdaMem, device: torch.device) -> bool:
    _header(4, "Single-Sample Overfit (200 steps)")

    seed_everything(42)

    B, L_ctx, L_q = 1, 256, 32

    # Fixed synthetic sample: use valid token IDs
    context_ids = torch.randint(100, 500, (B, L_ctx), device=device)
    context_mask = torch.ones(B, L_ctx, dtype=torch.bool, device=device)
    query_ids = torch.randint(100, 500, (B, L_q), device=device)
    query_mask = torch.ones(B, L_q, dtype=torch.bool, device=device)
    # Labels = query shifted (simple continuation target)
    labels = query_ids.clone()
    labels[:, :-1] = query_ids[:, 1:]
    labels[:, -1] = -100

    optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=1e-3)

    losses: list[float] = []
    model.train()

    for step in range(200):
        optimizer.zero_grad()
        out = model(
            context_ids=context_ids,
            context_mask=context_mask,
            query_ids=query_ids,
            query_mask=query_mask,
            labels=labels,
        )
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 1.0)
        optimizer.step()
        losses.append(out.loss.item())

        if step % 50 == 0 or step == 199:
            print(f"  Step {step:3d}: loss = {losses[-1]:.4f}")

    initial = losses[0]
    final = losses[-1]
    reduction = (initial - final) / initial * 100

    print(f"  Initial loss: {initial:.4f}")
    print(f"  Final loss:   {final:.4f}")
    print(f"  Reduction:    {reduction:.1f}%")

    passed = reduction > 50.0
    print(f"  Result: {_result(passed)}")
    return passed


# ---------------------------------------------------------------------------
# Check 5: Perplexity Baselines
# ---------------------------------------------------------------------------

def check_perplexity_baselines(model: AdaMem, device: torch.device) -> bool:
    _header(5, "Perplexity Baselines")

    seed_everything(42)
    model.eval()

    # Create a synthetic text: repeated sentence as context, slight variation as query
    tokenizer = model.tokenizer
    context_text = "The quick brown fox jumps over the lazy dog. " * 30
    query_text = "The quick brown fox jumps over the lazy dog."

    context_token_ids = tokenizer.encode(context_text, add_special_tokens=False)[:512]
    query_token_ids = tokenizer.encode(query_text, add_special_tokens=False)[:64]

    context_ids = torch.tensor([context_token_ids], dtype=torch.long, device=device)
    query_ids = torch.tensor([query_token_ids], dtype=torch.long, device=device)
    context_mask = torch.ones_like(context_ids, dtype=torch.bool)
    query_mask = torch.ones_like(query_ids, dtype=torch.bool)

    # Labels for the query (shifted)
    labels = query_ids.clone()
    labels[:, :-1] = query_ids[:, 1:]
    labels[:, -1] = -100

    # --- No-memory baseline: LLM directly on query ---
    with torch.no_grad():
        llm_out = model.llm(
            input_ids=query_ids,
            attention_mask=query_mask,
            labels=labels,
        )
        no_memory_loss = llm_out.loss.item()
        no_memory_ppl = torch.exp(torch.tensor(no_memory_loss)).item()

    print(f"  No-memory:     loss={no_memory_loss:.4f}, perplexity={no_memory_ppl:.2f}")

    # --- Random-memory baseline: random prefix embeddings ---
    K = model.config.resampler.n_latents
    D = model.config.d_llm
    with torch.no_grad():
        llm_dtype = model.llm.get_input_embeddings().weight.dtype
        random_memory = torch.randn(1, K, D, device=device, dtype=llm_dtype) * 0.02
        query_embeds = model.get_llm_embeddings(query_ids)
        prefix_embeds = torch.cat([random_memory, query_embeds], dim=1)
        prefix_mask = torch.ones(1, K + query_ids.shape[1], dtype=torch.long, device=device)
        mem_labels = torch.full((1, K), -100, dtype=torch.long, device=device)
        full_labels = torch.cat([mem_labels, labels], dim=1)

        rand_out = model.llm(
            inputs_embeds=prefix_embeds,
            attention_mask=prefix_mask,
            labels=full_labels,
        )
        random_memory_loss = rand_out.loss.item()
        random_memory_ppl = torch.exp(torch.tensor(random_memory_loss)).item()

    print(f"  Random-memory: loss={random_memory_loss:.4f}, perplexity={random_memory_ppl:.2f}")

    # --- AdaMem-memory: encode context, resample, forward ---
    with torch.no_grad():
        adamem_out = model(
            context_ids=context_ids,
            context_mask=context_mask,
            query_ids=query_ids,
            query_mask=query_mask,
            labels=labels,
        )
        adamem_loss = adamem_out.loss.item()
        adamem_ppl = torch.exp(torch.tensor(adamem_loss)).item()

    print(f"  AdaMem-memory: loss={adamem_loss:.4f}, perplexity={adamem_ppl:.2f}")

    # At initialization, AdaMem may not beat baselines, but it should produce
    # finite perplexity values
    import math
    passed = all(
        not math.isinf(p) and not math.isnan(p)
        for p in [no_memory_ppl, random_memory_ppl, adamem_ppl]
    )
    print(f"  All perplexities finite: {passed}")
    print(f"  Result: {_result(passed)}")
    return passed


# ---------------------------------------------------------------------------
# Check 6: Coarse Memory Caching
# ---------------------------------------------------------------------------

def check_coarse_memory_caching(model: AdaMem, device: torch.device) -> bool:
    _header(6, "Coarse Memory Caching (determinism)")

    model.eval()

    B, L_ctx = 2, 512
    context_ids = torch.randint(0, 1000, (B, L_ctx), device=device)
    context_mask = torch.ones(B, L_ctx, dtype=torch.bool, device=device)

    with torch.no_grad():
        mem1 = model.encode_context(context_ids, context_mask)
        mem2 = model.encode_context(context_ids, context_mask)

    max_diff = (mem1 - mem2).abs().max().item()
    mean_diff = (mem1 - mem2).abs().mean().item()

    print(f"  coarse_memory shape: {mem1.shape}")
    print(f"  Max absolute difference: {max_diff:.2e}")
    print(f"  Mean absolute difference: {mean_diff:.2e}")

    # Allow tiny floating-point differences
    passed = max_diff < 1e-4
    print(f"  Result: {_result(passed)}")
    return passed


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="AdaMem sanity checks with a real LLM."
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="Qwen/Qwen2.5-0.5B",
        help="Base LLM model name or path (default: Qwen/Qwen2.5-0.5B)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device: 'auto', 'cpu', 'cuda', or 'mps' (default: auto)",
    )
    args = parser.parse_args()

    if args.device == "auto":
        device = get_device()
    else:
        device = torch.device(args.device)
    print(f"Device: {device}")
    print(f"Model:  {args.model_name}")

    seed_everything(42)

    results: dict[str, bool] = {}

    # Check 1: Model Construction (also returns the model for subsequent checks)
    try:
        passed, model = check_model_construction(args.model_name, device)
        results["1. Model Construction"] = passed
    except Exception as e:
        print(f"  Result: FAIL -- {e}")
        results["1. Model Construction"] = False
        model = None

    if model is None:
        print("\nModel construction failed. Cannot run remaining checks.")
        sys.exit(1)

    # Check 2: Forward Pass
    try:
        results["2. Forward Pass"] = check_forward_pass(model, device)
    except Exception as e:
        print(f"  Result: FAIL -- {e}")
        results["2. Forward Pass"] = False

    # Check 3: Gradient Flow
    try:
        results["3. Gradient Flow"] = check_gradient_flow(model, device)
    except Exception as e:
        print(f"  Result: FAIL -- {e}")
        results["3. Gradient Flow"] = False

    # Check 4: Single-Sample Overfit
    try:
        results["4. Single-Sample Overfit"] = check_overfit(model, device)
    except Exception as e:
        print(f"  Result: FAIL -- {e}")
        results["4. Single-Sample Overfit"] = False

    # Check 5: Perplexity Baselines
    try:
        results["5. Perplexity Baselines"] = check_perplexity_baselines(model, device)
    except Exception as e:
        print(f"  Result: FAIL -- {e}")
        results["5. Perplexity Baselines"] = False

    # Check 6: Coarse Memory Caching
    try:
        results["6. Coarse Memory Caching"] = check_coarse_memory_caching(model, device)
    except Exception as e:
        print(f"  Result: FAIL -- {e}")
        results["6. Coarse Memory Caching"] = False

    # Summary
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    for name, passed in results.items():
        print(f"  {name:35s} {_result(passed)}")

    n_pass = sum(results.values())
    n_total = len(results)
    print(f"\n  {n_pass}/{n_total} checks passed.")

    if n_pass < n_total:
        sys.exit(1)


if __name__ == "__main__":
    main()
