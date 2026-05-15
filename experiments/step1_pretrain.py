#!/usr/bin/env python3
"""Phase 1 memory pretraining with ONLINE teacher distillation.

Custom training loop for maximum control over the teacher-student pipeline.
Supports single-GPU and multi-GPU (via accelerate).

Usage:
    # Single GPU
    python experiments/step1_pretrain.py --config experiments/configs/pretrain.yaml

    # Multi-GPU (8xH100)
    accelerate launch --num_processes 8 experiments/step1_pretrain.py \
        --config experiments/configs/pretrain.yaml

    # Pilot mode
    python experiments/step1_pretrain.py --config experiments/configs/pilot.yaml --pilot

    # Resume
    python experiments/step1_pretrain.py --config experiments/configs/pretrain.yaml \
        --resume outputs/pretrain/ckpt-5000
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from adamem.config import AdaMemConfig
from adamem.data.pretraining import PretrainingDataset, pretraining_collate_fn
from adamem.models.adamem import AdaMem, AdaMemOutput
from adamem.training.losses import PhaseLoss, PhaseLossOutput
from adamem.utils.misc import count_parameters, get_device, seed_everything

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# Silence noisy HTTP request logs from httpx / huggingface_hub
for _noisy in ("httpx", "huggingface_hub", "urllib3", "filelock"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)


# ---------------------------------------------------------------------------
# Accelerate helpers
# ---------------------------------------------------------------------------

def setup_accelerator():
    """Initialize accelerate if available, otherwise return None."""
    try:
        from accelerate import Accelerator
        accelerator = Accelerator(mixed_precision="bf16")
        return accelerator
    except ImportError:
        return None


def is_main_process(accelerator) -> bool:
    """Check if this is the main process (or single-GPU mode)."""
    if accelerator is None:
        return True
    return accelerator.is_main_process


def unwrap_model(model, accelerator) -> AdaMem:
    """Unwrap DDP-wrapped model for direct attribute access."""
    if accelerator is None:
        return model
    return accelerator.unwrap_model(model)


# ---------------------------------------------------------------------------
# Learning rate schedule
# ---------------------------------------------------------------------------

def get_cosine_schedule_with_warmup(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float = 0.1,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Cosine annealing with linear warmup."""

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ---------------------------------------------------------------------------
# Teacher logits generation
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_teacher_logits(
    model: AdaMem,
    context_ids: torch.Tensor,   # [B, N, P]
    context_mask: torch.Tensor,  # [B, N, P]
    query_ids: torch.Tensor,     # [B, Lq]
    query_mask: torch.Tensor,    # [B, Lq]
    K: int,                      # number of memory tokens in student
) -> torch.Tensor:
    """
    Run the frozen LLM with full context + query to produce teacher logits.

    The teacher sees the full uncompressed context concatenated with the query.
    We extract logits at the query positions, then pad with zeros at the
    K memory-prefix positions so the teacher logits shape matches the student
    logits shape [B, K + Lq, V].
    """
    B = context_ids.shape[0]
    Lq = query_ids.shape[1]

    # Flatten context: [B, N, P] -> [B, L_ctx]
    flat_ctx_ids = context_ids.reshape(B, -1)
    flat_ctx_mask = context_mask.reshape(B, -1)

    # Concatenate: [context; query]
    full_ids = torch.cat([flat_ctx_ids, query_ids], dim=1)
    full_mask = torch.cat([flat_ctx_mask, query_mask], dim=1)

    # Forward through frozen LLM
    outputs = model.llm(
        input_ids=full_ids,
        attention_mask=full_mask,
    )
    full_logits = outputs.logits

    # Extract logits at query positions (last Lq positions)
    L_ctx = flat_ctx_ids.shape[1]
    teacher_query_logits = full_logits[:, L_ctx:, :]

    # Pad with zeros at memory prefix positions to match student shape
    V = full_logits.shape[-1]
    teacher_padded = torch.zeros(B, K + Lq, V, device=full_logits.device, dtype=full_logits.dtype)
    teacher_padded[:, K:, :] = teacher_query_logits

    return teacher_padded


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_validation(
    model: AdaMem,
    dataloader: DataLoader,
    device: torch.device,
    max_batches: int = 50,
) -> float:
    """Compute continuation perplexity on held-out data."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    for i, batch in enumerate(dataloader):
        if i >= max_batches:
            break

        context_ids = batch["context_ids"].to(device)
        context_mask = batch["context_mask"].to(device)
        query_ids = batch["query_ids"].to(device)
        query_mask = batch["query_mask"].to(device)
        labels = batch["labels"].to(device)

        out = model(
            context_ids=context_ids,
            context_mask=context_mask,
            query_ids=query_ids,
            query_mask=query_mask,
            labels=labels,
        )

        if out.loss is not None:
            n_tokens = (labels != -100).sum().item()
            total_loss += out.loss.item() * n_tokens
            total_tokens += n_tokens

    model.train()

    if total_tokens == 0:
        return float("inf")

    avg_loss = total_loss / total_tokens
    return math.exp(avg_loss)


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------

def save_checkpoint(
    model: AdaMem,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    step: int,
    config: AdaMemConfig,
    checkpoint_dir: Path,
    metrics: dict[str, float] | None = None,
) -> Path:
    """Save a checkpoint directory."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    component_state = {
        "step": step,
        "chunk_encoder": model.chunk_encoder.state_dict(),
        "resampler": model.resampler.state_dict(),
        "projection": model.projection.state_dict(),
        "decoder_interface": model.decoder_interface.state_dict(),
    }

    torch.save(
        {
            **component_state,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
        },
        checkpoint_dir / "training_state.pt",
    )

    torch.save(component_state, checkpoint_dir / "model.pt")
    torch.save(optimizer.state_dict(), checkpoint_dir / "optimizer.pt")
    torch.save(scheduler.state_dict(), checkpoint_dir / "scheduler.pt")

    meta = {
        "step": step,
        "phase": 1,
        "metrics": metrics or {},
        "timestamp": time.time(),
    }
    with open(checkpoint_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    config.to_yaml(checkpoint_dir / "config.yaml")
    logger.info("Checkpoint saved to %s", checkpoint_dir)
    return checkpoint_dir


def load_checkpoint(
    path: Path,
    model: AdaMem,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
) -> int:
    """Load checkpoint and return the training step."""
    state = torch.load(path / "training_state.pt", map_location="cpu", weights_only=True)

    model.chunk_encoder.load_state_dict(state["chunk_encoder"])
    model.resampler.load_state_dict(state["resampler"])
    model.projection.load_state_dict(state["projection"])
    model.decoder_interface.load_state_dict(state["decoder_interface"])

    if optimizer is not None and "optimizer" in state:
        optimizer.load_state_dict(state["optimizer"])
    if scheduler is not None and "scheduler" in state:
        scheduler.load_state_dict(state["scheduler"])

    step = state.get("step", 0)
    logger.info("Resumed from step %d (checkpoint: %s)", step, path)
    return step


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="AdaMem Phase 1 Pretraining")
    parser.add_argument(
        "--config", type=str, required=True,
        help="Path to YAML config file",
    )
    parser.add_argument(
        "--pilot", action="store_true",
        help="Pilot mode: 10M tokens, 1000 steps, for quick validation",
    )
    parser.add_argument(
        "--resume", type=str, default=None,
        help="Path to checkpoint directory to resume from",
    )
    parser.add_argument(
        "--device", type=str, default="auto",
        help="Device: 'auto', 'cpu', 'cuda', or 'mps' (ignored with accelerate)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Override output directory from config.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override random seed from config.",
    )
    parser.add_argument(
        "--no_wandb", action="store_true",
        help="Disable W&B logging",
    )
    args = parser.parse_args()

    # ---- Accelerate ----
    accelerator = setup_accelerator()
    use_ddp = accelerator is not None and accelerator.num_processes > 1

    if use_ddp and is_main_process(accelerator):
        logger.info("Multi-GPU mode: %d processes", accelerator.num_processes)

    # ---- Load config ----
    config = AdaMemConfig.from_yaml(args.config)
    phase_cfg = config.training.phase1

    # ---- Pilot overrides ----
    if args.pilot:
        if is_main_process(accelerator):
            logger.info("PILOT MODE: 10M tokens, 1000 steps")
        config.data.pretrain_max_tokens = 10_000_000
        phase_cfg.max_steps = 1000
        phase_cfg.warmup_steps = 100
        config.training.log_every = 10
        config.training.eval_every = 200
        config.training.save_every = 500

    # ---- CLI overrides ----
    if args.output_dir is not None:
        config.training.output_dir = args.output_dir
    if args.seed is not None:
        config.training.seed = args.seed

    # ---- Device ----
    if use_ddp:
        device = accelerator.device
    elif args.device == "auto":
        device = get_device()
    else:
        device = torch.device(args.device)

    if is_main_process(accelerator):
        logger.info("Device: %s", device)

    # ---- Seed ----
    seed_everything(config.training.seed)

    # ---- Precision ----
    # With accelerate, mixed precision is handled by the Accelerator
    use_amp = not use_ddp and config.training.bf16 and device.type == "cuda"
    amp_dtype = torch.bfloat16 if config.training.bf16 else torch.float16

    # ---- Build model ----
    if is_main_process(accelerator):
        logger.info("Building AdaMem model...")
    model = AdaMem(config.model)
    llm_dtype = torch.bfloat16 if device.type != "cpu" else torch.float32
    model.setup_llm(config.model.base_llm, freeze=phase_cfg.freeze_llm, dtype=llm_dtype)
    model = model.to(device)

    if is_main_process(accelerator):
        logger.info(count_parameters(model))
        logger.info("Trainable AdaMem params: %s", f"{model.num_trainable_params():,}")

    # ---- Optimizer ----
    optimizer = torch.optim.AdamW(
        model.trainable_parameters(),
        lr=phase_cfg.lr,
        weight_decay=config.training.weight_decay,
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        warmup_steps=phase_cfg.warmup_steps,
        total_steps=phase_cfg.max_steps,
    )

    # ---- Resume ----
    start_step = 0
    if args.resume:
        # Don't load scheduler state — it may be corrupted by accelerate's
        # step multiplication. Instead, fast-forward a fresh scheduler.
        start_step = load_checkpoint(
            Path(args.resume), model, optimizer, scheduler=None,
        )
        for _ in range(start_step):
            scheduler.step()
        if is_main_process(accelerator):
            logger.info("Scheduler reset and advanced to step %d (lr=%.2e)",
                        start_step, scheduler.get_last_lr()[0])

    # ---- Loss function ----
    loss_fn = PhaseLoss(phase=1, alpha=phase_cfg.alpha)

    # ---- Dataset & DataLoader ----
    if is_main_process(accelerator):
        logger.info("Setting up streaming dataset...")
    max_samples_pilot = None
    if args.pilot:
        avg_tokens_per_sample = config.data.max_context_len + config.data.max_query_len
        max_samples_pilot = config.data.pretrain_max_tokens // avg_tokens_per_sample

    # Each DDP process uses a different seed so they read different data shards
    data_seed = config.training.seed
    if use_ddp:
        data_seed += accelerator.process_index

    train_dataset = PretrainingDataset(
        tokenizer=model.tokenizer,
        data_config=config.data,
        model_config=config.model,
        split="train",
        seed=data_seed,
        max_samples=max_samples_pilot,
    )

    # Streaming IterableDataset works best with num_workers=0 (main process).
    # Multi-worker spawns separate processes that each re-initialize the stream,
    # causing slow startup. Local parquet I/O is fast enough single-threaded.
    num_workers = 0
    train_loader = DataLoader(
        train_dataset,
        batch_size=phase_cfg.batch_size,
        collate_fn=pretraining_collate_fn,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    val_dataset = PretrainingDataset(
        tokenizer=model.tokenizer,
        data_config=config.data,
        model_config=config.model,
        split="train",
        seed=config.training.seed + 1,
        max_samples=200,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=phase_cfg.batch_size,
        collate_fn=pretraining_collate_fn,
        num_workers=0,
    )

    # ---- Accelerate prepare ----
    # Don't prepare train_loader: batches have variable-size tensors (different
    # chunk counts per sample), so accelerate's batch dispatch would fail.
    # Each process fetches its own batch independently (different data_seed).
    if use_ddp:
        # Don't prepare scheduler: accelerate multiplies steps by num_processes,
        # causing the cosine schedule to complete in 1/N of the intended steps.
        model, optimizer = accelerator.prepare(model, optimizer)

    # ---- W&B (main process only) ----
    wandb_run = None
    if not args.no_wandb and is_main_process(accelerator):
        try:
            import wandb
            import dataclasses
            run_name = config.training.wandb_run or "pretrain-phase1"
            if args.pilot:
                run_name += "-pilot"
            if use_ddp:
                run_name += f"-{accelerator.num_processes}gpu"
            wandb_run = wandb.init(
                project=config.training.wandb_project,
                name=run_name,
                config=dataclasses.asdict(config),
                resume="allow" if args.resume else None,
            )
        except ImportError:
            logger.warning("wandb not installed, skipping logging")
        except Exception as e:
            logger.warning("wandb init failed: %s", e)

    # ---- Output dir ----
    output_dir = Path(config.training.output_dir)
    if is_main_process(accelerator):
        output_dir.mkdir(parents=True, exist_ok=True)
        config.to_yaml(output_dir / "config.yaml")

    # ---- Training ----
    K = config.model.resampler.n_latents
    grad_accum = phase_cfg.grad_accum_steps
    global_step = start_step
    accum_loss = 0.0
    accum_cont_loss = 0.0
    accum_distill_loss = 0.0
    accum_count = 0
    tokens_seen = 0
    t_start = time.time()

    model.train()
    if is_main_process(accelerator):
        logger.info("Starting training from step %d to %d", global_step, phase_cfg.max_steps)
        logger.info("Fetching first batch (streaming from HuggingFace, may take a moment)...")

    data_iter = iter(train_loader)

    while global_step < phase_cfg.max_steps:
        optimizer.zero_grad()

        for micro_step in range(grad_accum):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                batch = next(data_iter)

            context_ids = batch["context_ids"].to(device)
            context_mask = batch["context_mask"].to(device)
            query_ids = batch["query_ids"].to(device)
            query_mask = batch["query_mask"].to(device)
            labels = batch["labels"].to(device)

            # Track tokens
            n_ctx_tokens = context_mask.sum().item()
            n_q_tokens = query_mask.sum().item()
            tokens_seen += int(n_ctx_tokens + n_q_tokens)

            raw_model = unwrap_model(model, accelerator)

            # Determine autocast context
            if use_ddp:
                amp_ctx = accelerator.autocast()
            else:
                amp_ctx = torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp)

            with amp_ctx:
                # 1. Student path
                student_out: AdaMemOutput = model(
                    context_ids=context_ids,
                    context_mask=context_mask,
                    query_ids=query_ids,
                    query_mask=query_mask,
                    labels=labels,
                )

                # 2. Teacher path
                teacher_logits = compute_teacher_logits(
                    raw_model, context_ids, context_mask,
                    query_ids, query_mask, K,
                )

                # 3. Build full labels
                B_cur = labels.shape[0]
                Lq = labels.shape[1]
                mem_labels = torch.full(
                    (B_cur, K), -100, dtype=labels.dtype, device=labels.device,
                )
                labels_full = torch.cat([mem_labels, labels], dim=1)

                # 4. Compute loss
                loss_out: PhaseLossOutput = loss_fn(
                    logits=student_out.logits,
                    labels=labels_full,
                    teacher_logits=teacher_logits,
                )

                loss = loss_out.total / grad_accum

            # Backward
            if use_ddp:
                accelerator.backward(loss)
            else:
                loss.backward()

            accum_loss += loss_out.total.item()
            if loss_out.continuation is not None:
                accum_cont_loss += loss_out.continuation.item()
            if loss_out.distill is not None:
                accum_distill_loss += loss_out.distill.item()
            accum_count += 1

        # Gradient clipping
        if use_ddp:
            accelerator.clip_grad_norm_(raw_model.trainable_parameters(), config.training.max_grad_norm)
        else:
            torch.nn.utils.clip_grad_norm_(
                model.trainable_parameters(),
                config.training.max_grad_norm,
            )

        optimizer.step()
        scheduler.step()
        global_step += 1

        # ---- Logging (main process only) ----
        if global_step % config.training.log_every == 0 and is_main_process(accelerator):
            elapsed = time.time() - t_start
            throughput = tokens_seen / elapsed if elapsed > 0 else 0
            if use_ddp:
                # Approximate total throughput across all GPUs
                throughput *= accelerator.num_processes
            avg_loss = accum_loss / max(accum_count, 1)
            avg_cont = accum_cont_loss / max(accum_count, 1)
            avg_distill = accum_distill_loss / max(accum_count, 1)
            lr_current = scheduler.get_last_lr()[0]

            gn_str = ""  # grad_norm not easily available with accelerate clip

            logger.info(
                "step=%d  loss=%.4f  cont=%.4f  distill=%.4f  "
                "lr=%.2e  tok/s=%.0f  tokens=%s",
                global_step, avg_loss, avg_cont, avg_distill,
                lr_current,
                throughput, f"{tokens_seen:,}",
            )

            if wandb_run is not None:
                import wandb
                wandb.log(
                    {
                        "train/loss": avg_loss,
                        "train/continuation_loss": avg_cont,
                        "train/distill_loss": avg_distill,
                        "train/lr": lr_current,
                        "train/throughput_tok_s": throughput,
                        "train/tokens_seen": tokens_seen,
                    },
                    step=global_step,
                )

            accum_loss = 0.0
            accum_cont_loss = 0.0
            accum_distill_loss = 0.0
            accum_count = 0

        # ---- Validation (main process only) ----
        if global_step % config.training.eval_every == 0 and is_main_process(accelerator):
            eval_model = unwrap_model(model, accelerator)
            ppl = run_validation(eval_model, val_loader, device, max_batches=20)
            logger.info("step=%d  val_perplexity=%.2f", global_step, ppl)

            if wandb_run is not None:
                import wandb
                wandb.log({"val/perplexity": ppl}, step=global_step)

            model.train()

        # ---- Checkpointing (main process only) ----
        if global_step % config.training.save_every == 0 and is_main_process(accelerator):
            save_model = unwrap_model(model, accelerator)
            save_checkpoint(
                save_model,
                optimizer,
                scheduler,
                global_step,
                config,
                output_dir / f"ckpt-{global_step}",
                metrics={"val_perplexity": ppl} if "ppl" in locals() else None,
            )

    # ---- Final save ----
    if is_main_process(accelerator):
        save_model = unwrap_model(model, accelerator)
        save_checkpoint(
            save_model,
            optimizer,
            scheduler,
            global_step,
            config,
            output_dir / "final",
            metrics={"val_perplexity": ppl} if "ppl" in locals() else None,
        )
        logger.info("Training complete. Final step: %d", global_step)

    if wandb_run is not None:
        import wandb
        wandb.finish()

    if use_ddp:
        accelerator.wait_for_everyone()


if __name__ == "__main__":
    main()
