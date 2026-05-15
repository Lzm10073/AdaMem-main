#!/usr/bin/env python3
"""
Phase 2 task fine-tuning for AdaMem.

Trains the chunk encoder, resampler, and projection on QA-style long-context
benchmarks using a composite loss: answer NLL + contrastive + diversity.

Usage (single GPU):
    python experiments/step2_finetune.py \
        --config experiments/configs/finetune_longbench.yaml \
        --checkpoint outputs/pretrain/final/

Usage (multi-GPU with accelerate):
    accelerate launch --num_processes 8 experiments/step2_finetune.py \
        --config experiments/configs/finetune_longbench.yaml \
        --checkpoint outputs/pretrain/final/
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
from typing import Any

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from adamem.config import AdaMemConfig
from adamem.data.task_data import TaskDataset, build_task_collate_fn
from adamem.evaluation.metrics import EvalMetrics
from adamem.models.adamem import AdaMem
from adamem.training.losses import PhaseLoss
from adamem.utils.checkpoints import resolve_checkpoint_path
from adamem.utils.misc import count_parameters, get_device, seed_everything

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("step2_finetune")

# Silence noisy HTTP request logs
for _noisy in ("httpx", "huggingface_hub", "urllib3", "filelock", "datasets.load"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)


# ---------------------------------------------------------------------------
# Accelerate helpers (graceful fallback to single-GPU)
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
# Positive mask construction
# ---------------------------------------------------------------------------

def build_positive_mask(
    answer_chunk_idx: list[list[int]],
    n_chunks_max: int,
    S: int,
) -> torch.Tensor:
    """
    Build a boolean mask indicating which coarse-memory positions correspond
    to chunks that contain the answer.

    Each chunk i in the context maps to S consecutive memory positions:
        [i*S, i*S+1, ..., i*S+S-1]

    Args:
        answer_chunk_idx: Per-sample list of chunk indices that contain the answer.
        n_chunks_max: Maximum number of context chunks in the batch.
        S: Number of summary states per chunk (config.model.chunk_encoder.summary_per_chunk).

    Returns:
        positive_mask: [B, M] boolean tensor where M = n_chunks_max * S.
    """
    B = len(answer_chunk_idx)
    M = n_chunks_max * S
    mask = torch.zeros(B, M, dtype=torch.bool)
    for b, chunks in enumerate(answer_chunk_idx):
        for c in chunks:
            for s in range(S):
                pos = c * S + s
                if pos < M:
                    mask[b, pos] = True
    return mask


# ---------------------------------------------------------------------------
# Checkpoint loading / saving
# ---------------------------------------------------------------------------

def load_phase1_checkpoint(
    model: AdaMem,
    checkpoint_path: str | Path,
    device: torch.device,
) -> None:
    """
    Load Phase 1 checkpoint: chunk_encoder, resampler, projection state_dicts.

    Expects the checkpoint directory to contain:
        chunk_encoder.pt, resampler.pt, projection.pt
    or a single combined checkpoint file model.pt with nested keys.
    """
    resolved = resolve_checkpoint_path(checkpoint_path)
    logger.info("Resolved Phase 1 checkpoint to %s", resolved)

    if resolved.is_file():
        state = torch.load(resolved, map_location=device, weights_only=False)
        model_state = state.get("model_state_dict")
        if model_state is not None:
            model.load_state_dict(model_state, strict=False)
            return
        raise ValueError(f"Unsupported checkpoint file format: {resolved}")

    # New-style Phase 1 directory
    training_state = resolved / "training_state.pt"
    if training_state.exists():
        state = torch.load(training_state, map_location=device, weights_only=True)
        model.chunk_encoder.load_state_dict(state["chunk_encoder"])
        model.resampler.load_state_dict(state["resampler"])
        model.projection.load_state_dict(state["projection"])
        if "decoder_interface" in state:
            model.decoder_interface.load_state_dict(state["decoder_interface"])
        return

    combined_path = resolved / "model.pt"
    if combined_path.exists():
        state = torch.load(combined_path, map_location=device, weights_only=True)
        if "chunk_encoder" in state:
            model.chunk_encoder.load_state_dict(state["chunk_encoder"])
        if "resampler" in state:
            model.resampler.load_state_dict(state["resampler"])
        if "projection" in state:
            model.projection.load_state_dict(state["projection"])
        if "decoder_interface" in state:
            model.decoder_interface.load_state_dict(state["decoder_interface"])
        return

    raise FileNotFoundError(f"No supported checkpoint artifact found in {resolved}")


def load_phase2_checkpoint(
    model: AdaMem,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    checkpoint_path: str | Path,
    device: torch.device,
) -> int:
    """Resume Phase 2 training from a checkpoint directory."""
    resolved = resolve_checkpoint_path(checkpoint_path)
    if resolved.is_file():
        raise ValueError(
            f"Phase 2 resume expects a checkpoint directory, got file: {resolved}"
        )

    state = torch.load(resolved / "model.pt", map_location=device, weights_only=True)
    model.chunk_encoder.load_state_dict(state["chunk_encoder"])
    model.resampler.load_state_dict(state["resampler"])
    model.projection.load_state_dict(state["projection"])
    if "decoder_interface" in state:
        model.decoder_interface.load_state_dict(state["decoder_interface"])

    optimizer_path = resolved / "optimizer.pt"
    if optimizer_path.exists():
        optimizer.load_state_dict(torch.load(optimizer_path, map_location=device, weights_only=True))
    scheduler_path = resolved / "scheduler.pt"
    if scheduler is not None and scheduler_path.exists():
        scheduler.load_state_dict(torch.load(scheduler_path, map_location=device, weights_only=True))

    meta_path = resolved / "train_state.json"
    if meta_path.exists():
        with open(meta_path) as f:
            meta = json.load(f)
        return int(meta.get("step", 0))
    return 0


def save_checkpoint(
    model: AdaMem,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    step: int,
    output_dir: Path,
    config: AdaMemConfig,
    metrics: dict[str, Any] | None = None,
) -> None:
    """Save model checkpoint and training state."""
    if output_dir.name in {"best", "final"}:
        save_dir = output_dir
    else:
        save_dir = output_dir / f"step_{step:06d}"
    save_dir.mkdir(parents=True, exist_ok=True)

    # Save model components
    torch.save(
        {
            "chunk_encoder": model.chunk_encoder.state_dict(),
            "resampler": model.resampler.state_dict(),
            "projection": model.projection.state_dict(),
            "decoder_interface": model.decoder_interface.state_dict(),
        },
        save_dir / "model.pt",
    )

    # Save optimizer state
    torch.save(optimizer.state_dict(), save_dir / "optimizer.pt")
    if scheduler is not None:
        torch.save(scheduler.state_dict(), save_dir / "scheduler.pt")

    # Save training state
    train_state = {
        "step": step,
        "metrics": metrics,
    }
    with open(save_dir / "train_state.json", "w") as f:
        json.dump(train_state, f, indent=2, default=str)

    # Save config
    config.to_yaml(save_dir / "config.yaml")

    logger.info("Saved checkpoint at step %d to %s", step, save_dir)


# ---------------------------------------------------------------------------
# Generation-based evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_evaluation(
    model: AdaMem,
    data_loader: DataLoader,
    device: torch.device,
    max_samples: int = 50,
    max_new_tokens: int = 128,
) -> dict[str, float]:
    """
    Run generation-based evaluation on a subset of the data.

    For each sample, generates an answer using the model's generate() method,
    then computes token-level F1 and exact match against the reference answer.

    Args:
        model: AdaMem model in any mode (will be set to eval).
        data_loader: DataLoader for evaluation data.
        device: Device to run on.
        max_samples: Maximum number of samples to evaluate.
        max_new_tokens: Maximum tokens to generate per sample.

    Returns:
        Dictionary with f1, em, and n (number of samples evaluated).
    """
    model_was_training = model.training
    model.eval()
    metrics = EvalMetrics()
    tokenizer = model.tokenizer
    n_evaluated = 0

    for batch in data_loader:
        if n_evaluated >= max_samples:
            break

        context_ids = batch["context_ids"].to(device)
        context_mask = batch["context_mask"].to(device)
        query_ids = batch["query_ids"].to(device)
        query_mask = batch["query_mask"].to(device)
        labels = batch["labels"]  # [B, La] -- kept on CPU for decoding

        B = context_ids.shape[0]

        for b in range(B):
            if n_evaluated >= max_samples:
                break

            # Single-sample generation
            ctx_ids = context_ids[b : b + 1]
            ctx_mask = context_mask[b : b + 1]
            q_ids = query_ids[b : b + 1]
            q_mask = query_mask[b : b + 1]

            output_ids = model.generate(
                context_ids=ctx_ids,
                context_mask=ctx_mask,
                query_ids=q_ids,
                query_mask=q_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )

            prediction = tokenizer.decode(output_ids[0], skip_special_tokens=True)

            # Decode reference from labels (filter out -100 ignore tokens)
            label_ids = labels[b]
            valid_label_ids = label_ids[label_ids != -100]
            reference = tokenizer.decode(valid_label_ids, skip_special_tokens=True)

            metrics.add(prediction, reference)
            n_evaluated += 1

    results = metrics.compute(include_rouge=False)

    if model_was_training:
        model.train()

    return results


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(
    config: AdaMemConfig,
    checkpoint_dir: str | None,
    output_dir: str,
    resume_from: str | None = None,
    accelerator=None,
) -> None:
    """Main Phase 2 training loop."""
    use_ddp = accelerator is not None
    if use_ddp:
        device = accelerator.device
    else:
        device = get_device()
    phase_cfg = config.training.phase2
    output_path = Path(output_dir)
    if is_main_process(accelerator):
        output_path.mkdir(parents=True, exist_ok=True)
        # Save config
        config.to_yaml(output_path / "config.yaml")

    logger.info("Phase 2 fine-tuning configuration:")
    logger.info("  LR: %s, Warmup: %d, Max steps: %d", phase_cfg.lr, phase_cfg.warmup_steps, phase_cfg.max_steps)
    logger.info("  Batch size: %d, Grad accum: %d", phase_cfg.batch_size, phase_cfg.grad_accum_steps)
    logger.info("  Beta (contrastive): %s, Gamma (diversity): %s", phase_cfg.beta, phase_cfg.gamma)
    logger.info("  Device: %s (DDP: %s)", device, use_ddp)

    # Seed (offset per process for data diversity)
    data_seed = config.training.seed
    if use_ddp:
        data_seed += accelerator.process_index
    seed_everything(data_seed)

    # Build model
    logger.info("Building AdaMem model...")
    model = AdaMem(config.model)

    # Setup LLM
    dtype = torch.bfloat16 if config.training.bf16 else (torch.float16 if config.training.fp16 else torch.float32)
    model.setup_llm(freeze=phase_cfg.freeze_llm, dtype=dtype)

    # Load Phase 1 checkpoint
    if checkpoint_dir is not None:
        load_phase1_checkpoint(model, checkpoint_dir, device)

    model = model.to(device)
    logger.info("Model parameters: %s", count_parameters(model))

    # Summary per chunk (S)
    S = config.model.chunk_encoder.summary_per_chunk

    # Build loss function
    loss_fn = PhaseLoss(
        phase=2,
        beta=phase_cfg.beta,
        gamma=phase_cfg.gamma,
    )

    # Build optimizer (only trainable params: encoder + resampler + projection)
    trainable_params = model.trainable_parameters()
    optimizer = AdamW(
        trainable_params,
        lr=phase_cfg.lr,
        weight_decay=config.training.weight_decay,
    )
    logger.info("Trainable parameters: %d", sum(p.numel() for p in trainable_params))

    global_step = 0

    # Build LR scheduler: linear warmup then cosine decay
    warmup_scheduler = LinearLR(
        optimizer,
        start_factor=1e-6 / max(phase_cfg.lr, 1e-10),
        end_factor=1.0,
        total_iters=phase_cfg.warmup_steps,
    )
    cosine_scheduler = CosineAnnealingLR(
        optimizer,
        T_max=max(phase_cfg.max_steps - phase_cfg.warmup_steps, 1),
        eta_min=phase_cfg.lr * 0.01,
    )
    scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[phase_cfg.warmup_steps],
    )

    # Save tokenizer reference before DDP wrapping
    tokenizer = model.tokenizer

    # Wrap model + optimizer with accelerate for DDP
    # Don't prepare dataloader (variable-size batches) or scheduler
    # (accelerate multiplies steps by num_processes).
    if use_ddp:
        model, optimizer = accelerator.prepare(model, optimizer)

    # Keep a reference to the raw (unwrapped) model for param access
    raw_model = unwrap_model(model, accelerator)

    if resume_from is not None:
        global_step = load_phase2_checkpoint(model, optimizer, scheduler, resume_from, device)
        logger.info("Resumed Phase 2 training from step %d", global_step)

    # Build datasets
    logger.info("Loading training datasets: %s", config.data.task_datasets)
    train_datasets = []
    for ds_name in config.data.task_datasets:
        try:
            ds = TaskDataset(
                dataset_name=ds_name,
                tokenizer=tokenizer,
                data_config=config.data,
                model_config=config.model,
                split="train",
            )
            train_datasets.append(ds)
            logger.info("  Loaded %s: %d samples", ds_name, len(ds))
        except Exception as e:
            logger.warning("  Failed to load %s: %s", ds_name, e)

    if not train_datasets:
        logger.error("No training datasets loaded. Exiting.")
        return

    # Concatenate datasets
    if len(train_datasets) > 1:
        from torch.utils.data import ConcatDataset
        train_dataset = ConcatDataset(train_datasets)
    else:
        train_dataset = train_datasets[0]

    collate_fn = build_task_collate_fn(
        summary_per_chunk=config.model.chunk_encoder.summary_per_chunk,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=phase_cfg.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=config.data.num_workers,
        pin_memory=True,
        drop_last=True,
    )

    # Build eval dataset (use first task dataset for periodic evaluation)
    eval_loader = None
    try:
        eval_ds = TaskDataset(
            dataset_name=config.data.task_datasets[0],
            tokenizer=tokenizer,
            data_config=config.data,
            model_config=config.model,
            split="test",
            max_samples=200,
        )
        eval_loader = DataLoader(
            eval_ds,
            batch_size=1,
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=0,
        )
        logger.info("Eval dataset loaded: %d samples", len(eval_ds))
    except Exception as e:
        logger.warning("Failed to load eval dataset: %s. Skipping periodic eval.", e)

    # Mixed precision
    use_amp = config.training.bf16 or config.training.fp16
    amp_dtype = torch.bfloat16 if config.training.bf16 else torch.float16
    if not use_ddp:
        scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and device.type == "cuda"))
    else:
        scaler = None  # accelerate handles mixed precision

    # Optional: wandb logging (main process only)
    wandb_run = None
    if is_main_process(accelerator):
        try:
            import wandb
            run_name = config.training.wandb_run or f"phase2_{time.strftime('%Y%m%d_%H%M%S')}"
            if use_ddp:
                run_name += f"-{accelerator.num_processes}gpu"
            wandb_run = wandb.init(
                project=config.training.wandb_project,
                name=run_name,
                config={
                    "phase": 2,
                    "lr": phase_cfg.lr,
                    "batch_size": phase_cfg.batch_size,
                    "grad_accum_steps": phase_cfg.grad_accum_steps,
                    "beta": phase_cfg.beta,
                    "gamma": phase_cfg.gamma,
                    "max_steps": phase_cfg.max_steps,
                    "num_gpus": accelerator.num_processes if use_ddp else 1,
                },
            )
        except ImportError:
            logger.info("wandb not installed. Skipping experiment tracking.")
        except Exception as e:
            logger.warning("Failed to initialize wandb: %s", e)

    # -----------------------------------------------------------------------
    # Training loop
    # -----------------------------------------------------------------------
    logger.info("Starting Phase 2 training for %d steps...", phase_cfg.max_steps)
    model.train()
    accum_loss = 0.0
    accum_answer_loss = 0.0
    accum_contrastive_loss = 0.0
    accum_diversity_loss = 0.0
    accum_count = 0
    best_f1 = 0.0
    epoch = 0
    train_time = 0.0  # excludes eval time

    start_time = time.time()

    while global_step < phase_cfg.max_steps:
        epoch += 1
        if is_main_process(accelerator):
            logger.info("Epoch %d", epoch)

        for batch in train_loader:
            if global_step >= phase_cfg.max_steps:
                break

            # Move to device
            context_ids = batch["context_ids"].to(device)       # [B, N_max, P]
            context_mask = batch["context_mask"].to(device)     # [B, N_max, P]
            query_ids = batch["query_ids"].to(device)           # [B, Lq_max]
            query_mask = batch["query_mask"].to(device)         # [B, Lq_max]
            decoder_input_ids = batch["decoder_input_ids"].to(device)  # [B, Ld_max]
            decoder_attention_mask = batch["decoder_attention_mask"].to(device)  # [B, Ld_max]
            labels = batch["labels"].to(device)                 # [B, Ld_max]
            positive_mask = batch["positive_mask"].to(device)   # [B, M]

            # Forward pass with mixed precision
            if use_ddp:
                amp_ctx = accelerator.autocast()
            else:
                amp_ctx = torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp)

            with amp_ctx:
                output = model(
                    context_ids=context_ids,
                    context_mask=context_mask,
                    query_ids=query_ids,
                    query_mask=query_mask,
                    decoder_input_ids=decoder_input_ids,
                    decoder_attention_mask=decoder_attention_mask,
                    labels=labels,
                )

                # Strip memory prefix from logits to align with labels
                K = output.memory_tokens.shape[1]
                logits = output.logits[:, K:, :]

                # Compute Phase 2 composite loss
                loss_out = loss_fn(
                    logits=logits,
                    labels=labels,
                    cross_attn_weights=output.cross_attn_weights,
                    positive_mask=positive_mask,
                )

                loss = loss_out.total / phase_cfg.grad_accum_steps

            # Backward
            if use_ddp:
                accelerator.backward(loss)
            else:
                scaler.scale(loss).backward()

            # Accumulate metrics for logging
            accum_loss += loss_out.total.item()
            accum_answer_loss += (loss_out.answer.item() if loss_out.answer is not None else 0.0)
            accum_contrastive_loss += (loss_out.contrastive.item() if loss_out.contrastive is not None else 0.0)
            accum_diversity_loss += (loss_out.diversity.item() if loss_out.diversity is not None else 0.0)
            accum_count += 1

            # Gradient accumulation step
            if accum_count % phase_cfg.grad_accum_steps == 0:
                # Gradient clipping
                if use_ddp:
                    accelerator.clip_grad_norm_(raw_model.trainable_parameters(), config.training.max_grad_norm)
                    optimizer.step()
                else:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(trainable_params, config.training.max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()

                optimizer.zero_grad()
                scheduler.step()

                global_step += 1

                # Logging (main process only)
                if global_step % config.training.log_every == 0 and is_main_process(accelerator):
                    avg_loss = accum_loss / accum_count
                    avg_answer = accum_answer_loss / accum_count
                    avg_contrastive = accum_contrastive_loss / accum_count
                    avg_diversity = accum_diversity_loss / accum_count
                    train_time += time.time() - start_time
                    start_time = time.time()
                    steps_per_sec = global_step / train_time if train_time > 0 else 0.0

                    logger.info(
                        "Step %d/%d | loss: %.4f (ans: %.4f, ctr: %.4f, div: %.4f) | "
                        "lr: %.2e | speed: %.2f steps/s",
                        global_step,
                        phase_cfg.max_steps,
                        avg_loss,
                        avg_answer,
                        avg_contrastive,
                        avg_diversity,
                        scheduler.get_last_lr()[0],
                        steps_per_sec,
                    )

                    if wandb_run is not None:
                        wandb_run.log(
                            {
                                "train/loss": avg_loss,
                                "train/answer_loss": avg_answer,
                                "train/contrastive_loss": avg_contrastive,
                                "train/diversity_loss": avg_diversity,
                                "train/lr": scheduler.get_last_lr()[0],
                                "train/step": global_step,
                            },
                            step=global_step,
                        )

                    accum_loss = 0.0
                    accum_answer_loss = 0.0
                    accum_contrastive_loss = 0.0
                    accum_diversity_loss = 0.0
                    accum_count = 0

                # Periodic evaluation (main process only)
                if eval_loader is not None and global_step % config.training.eval_every == 0 and is_main_process(accelerator):
                    # Pause train timer during eval
                    train_time += time.time() - start_time
                    logger.info("Running evaluation at step %d...", global_step)
                    eval_model = unwrap_model(model, accelerator)
                    eval_results = run_evaluation(
                        eval_model, eval_loader, device,
                        max_samples=50,
                        max_new_tokens=config.data.max_answer_len,
                    )
                    logger.info(
                        "Eval step %d: F1=%.4f, EM=%.4f (n=%d)",
                        global_step,
                        eval_results["f1"],
                        eval_results["em"],
                        int(eval_results["n"]),
                    )

                    if wandb_run is not None:
                        wandb_run.log(
                            {
                                "eval/f1": eval_results["f1"],
                                "eval/em": eval_results["em"],
                            },
                            step=global_step,
                        )

                    # Save best model
                    if eval_results["f1"] > best_f1:
                        best_f1 = eval_results["f1"]
                        save_model = unwrap_model(model, accelerator)
                        save_checkpoint(
                            save_model, optimizer, scheduler, global_step,
                            output_path / "best",
                            config,
                            metrics=eval_results,
                        )
                        logger.info("New best F1: %.4f", best_f1)

                    model.train()
                    start_time = time.time()  # resume train timer

                # Periodic checkpoint save (main process only)
                if global_step % config.training.save_every == 0 and is_main_process(accelerator):
                    save_model = unwrap_model(model, accelerator)
                    save_checkpoint(
                        save_model, optimizer, scheduler, global_step,
                        output_path,
                        config,
                    )

    # Synchronize before final save
    if use_ddp:
        accelerator.wait_for_everyone()

    # Save final checkpoint (main process only)
    if is_main_process(accelerator):
        save_model = unwrap_model(model, accelerator)
        save_checkpoint(
            save_model, optimizer, scheduler, global_step,
            output_path / "final",
            config,
        )

    total_time = time.time() - start_time
    if is_main_process(accelerator):
        logger.info(
            "Phase 2 training complete. %d steps in %.1f minutes. Best F1: %.4f",
            global_step,
            total_time / 60,
            best_f1,
        )

    if wandb_run is not None:
        wandb_run.finish()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AdaMem Phase 2: Task fine-tuning",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to Phase 1 checkpoint directory.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Override output directory from config.",
    )
    parser.add_argument(
        "--resume_from",
        type=str,
        default=None,
        help="Resume training from a Phase 2 checkpoint directory.",
    )
    # Override individual training params
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate.")
    parser.add_argument("--max_steps", type=int, default=None, help="Override max training steps.")
    parser.add_argument("--batch_size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--grad_accum_steps", type=int, default=None, help="Override gradient accumulation steps.")
    parser.add_argument("--beta", type=float, default=None, help="Override contrastive loss weight.")
    parser.add_argument("--gamma", type=float, default=None, help="Override diversity loss weight.")
    parser.add_argument("--eval_every", type=int, default=None, help="Override eval frequency.")
    parser.add_argument("--save_every", type=int, default=None, help="Override save frequency.")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Initialize accelerate (returns None if not available or single-GPU)
    accelerator = setup_accelerator()

    # Load config
    config = AdaMemConfig.from_yaml(args.config)

    # Force phase 2
    config.training.phase = 2

    # Apply CLI overrides
    if args.lr is not None:
        config.training.phase2.lr = args.lr
    if args.max_steps is not None:
        config.training.phase2.max_steps = args.max_steps
    if args.batch_size is not None:
        config.training.phase2.batch_size = args.batch_size
    if args.grad_accum_steps is not None:
        config.training.phase2.grad_accum_steps = args.grad_accum_steps
    if args.beta is not None:
        config.training.phase2.beta = args.beta
    if args.gamma is not None:
        config.training.phase2.gamma = args.gamma
    if args.eval_every is not None:
        config.training.eval_every = args.eval_every
    if args.save_every is not None:
        config.training.save_every = args.save_every
    if args.seed is not None:
        config.training.seed = args.seed

    output_dir = args.output_dir or config.training.output_dir

    train(
        config=config,
        checkpoint_dir=args.checkpoint,
        output_dir=output_dir,
        resume_from=args.resume_from,
        accelerator=accelerator,
    )


if __name__ == "__main__":
    main()
