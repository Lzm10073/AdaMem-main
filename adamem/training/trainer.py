"""AdaMem multi-phase trainer with Accelerate, mixed-precision, and W&B logging."""

from __future__ import annotations

import logging
import math
import os
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from accelerate import Accelerator
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset

from adamem.config import (
    AdaMemConfig,
    Phase1Config,
    Phase2Config,
    Phase3Config,
    TrainingConfig,
)
from adamem.models.adamem import AdaMem, AdaMemOutput
from adamem.training.losses import PhaseLoss, PhaseLossOutput

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# LR schedule: linear warmup followed by cosine decay
# ---------------------------------------------------------------------------


def _build_cosine_schedule(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    max_steps: int,
) -> LambdaLR:
    """Linear warmup followed by cosine decay to 0."""

    def lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return current_step / max(1, warmup_steps)
        progress = (current_step - warmup_steps) / max(
            1, max_steps - warmup_steps
        )
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return LambdaLR(optimizer, lr_lambda)


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------


class AdaMemTrainer:
    """
    Multi-phase trainer for AdaMem.

    Handles:
      - Phase-aware parameter freezing / unfreezing and loss selection
      - Gradient accumulation
      - Mixed precision (bf16 / fp16 via Accelerate)
      - Linear-warmup + cosine-decay LR scheduling
      - Weights & Biases logging
      - Checkpointing (save / resume)
      - Evaluation loop
      - Distributed training via ``accelerate``
    """

    def __init__(
        self,
        model: AdaMem,
        config: AdaMemConfig,
        accelerator: Accelerator | None = None,
    ):
        self.model = model
        self.config = config
        self.training_cfg: TrainingConfig = config.training

        # Accelerator
        if accelerator is not None:
            self.accelerator = accelerator
        else:
            mixed_precision = "no"
            if self.training_cfg.bf16:
                mixed_precision = "bf16"
            elif self.training_cfg.fp16:
                mixed_precision = "fp16"

            default_phase = self.training_cfg.phase
            pcfg = self._phase_cfg(default_phase)
            grad_accum = getattr(pcfg, "grad_accum_steps", 1)

            log_with = "wandb" if self.training_cfg.wandb_project else None
            self.accelerator = Accelerator(
                gradient_accumulation_steps=grad_accum,
                mixed_precision=mixed_precision,
                log_with=log_with,
            )

        self.global_step: int = 0

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _phase_cfg(self, phase: int) -> Phase1Config | Phase2Config | Phase3Config:
        """Return the phase-specific config."""
        if phase == 1:
            return self.training_cfg.phase1
        elif phase == 2:
            return self.training_cfg.phase2
        elif phase == 3:
            return self.training_cfg.phase3
        raise ValueError(f"Invalid phase: {phase}")

    def _build_optimizer(self, phase: int) -> AdamW:
        """Build AdamW optimizer with phase-appropriate LR and weight decay."""
        pcfg = self._phase_cfg(phase)

        if phase == 3:
            # Separate param groups for encoder modules vs. decoder
            assert isinstance(pcfg, Phase3Config)
            encoder_params = [
                p
                for m in [
                    self.model.chunk_encoder,
                    self.model.resampler,
                    self.model.projection,
                    self.model.decoder_interface,
                ]
                for p in m.parameters()
                if p.requires_grad
            ]
            decoder_params = [
                p for p in self.model.llm.parameters() if p.requires_grad
            ]
            param_groups = [
                {
                    "params": encoder_params,
                    "lr": pcfg.lr_encoder,
                },
                {
                    "params": decoder_params,
                    "lr": pcfg.lr_decoder,
                },
            ]
            return AdamW(
                param_groups,
                weight_decay=self.training_cfg.weight_decay,
            )
        else:
            trainable = [p for p in self.model.parameters() if p.requires_grad]
            return AdamW(
                trainable,
                lr=pcfg.lr,
                weight_decay=self.training_cfg.weight_decay,
            )

    def _build_loss(self, phase: int) -> PhaseLoss:
        """Construct the composite loss function for the given phase."""
        pcfg = self._phase_cfg(phase)

        if phase == 1:
            assert isinstance(pcfg, Phase1Config)
            return PhaseLoss(phase=1, alpha=pcfg.alpha)
        elif phase in (2, 3):
            beta = getattr(pcfg, "beta", 0.1)
            gamma = getattr(pcfg, "gamma", 0.01)
            return PhaseLoss(phase=phase, beta=beta, gamma=gamma)
        raise ValueError(f"Invalid phase: {phase}")

    def _configure_model_for_phase(self, phase: int) -> None:
        """Freeze / unfreeze parameters according to the phase."""
        pcfg = self._phase_cfg(phase)

        if phase == 1:
            assert isinstance(pcfg, Phase1Config)
            if pcfg.freeze_llm:
                self.model.freeze_llm()
        elif phase == 2:
            assert isinstance(pcfg, Phase2Config)
            if pcfg.freeze_llm:
                self.model.freeze_llm()
        elif phase == 3:
            assert isinstance(pcfg, Phase3Config)
            # Freeze everything first, then selectively unfreeze
            self.model.freeze_llm()
            self.model.unfreeze_llm_top_layers(pcfg.unfreeze_top_n_layers)

    def _grad_accum_steps(self, phase: int) -> int:
        pcfg = self._phase_cfg(phase)
        return getattr(pcfg, "grad_accum_steps", 1)

    # ------------------------------------------------------------------
    # W&B helpers
    # ------------------------------------------------------------------

    def _init_wandb(self, phase: int) -> None:
        """Initialize W&B tracking via Accelerate."""
        if not self.training_cfg.wandb_project:
            return

        run_name = self.training_cfg.wandb_run or f"adamem-phase{phase}"
        self.accelerator.init_trackers(
            project_name=self.training_cfg.wandb_project,
            config={
                "phase": phase,
                "model": self.config.model.__dict__,
                "training": self.training_cfg.__dict__,
            },
            init_kwargs={"wandb": {"name": run_name}},
        )

    def _log_metrics(self, metrics: dict[str, float], step: int) -> None:
        """Log metrics via Accelerate (dispatches to W&B if configured)."""
        self.accelerator.log(metrics, step=step)

    # ------------------------------------------------------------------
    # Main training loop
    # ------------------------------------------------------------------

    def train(
        self,
        phase: int,
        dataset: Dataset,
        eval_dataset: Dataset | None = None,
        dataloader_kwargs: dict[str, Any] | None = None,
        resume_from: str | Path | None = None,
    ) -> None:
        """
        Run the training loop for a given phase.

        Args:
            phase: Training phase (1, 2, or 3).
            dataset: Training dataset.  Each sample should be a dict with
                keys consumed by ``_training_step``.
            eval_dataset: Optional dataset for periodic validation.
            dataloader_kwargs: Extra kwargs for ``DataLoader`` (e.g. collate_fn).
            resume_from: Path to a checkpoint directory saved by
                ``save_checkpoint``.  Must be provided here (not via a
                separate call) because ``load_state`` requires
                ``accelerator.prepare()`` to have been called first.
        """
        pcfg = self._phase_cfg(phase)
        max_steps: int = pcfg.max_steps
        grad_accum = self._grad_accum_steps(phase)

        # ---- configure model -------------------------------------------------
        self._configure_model_for_phase(phase)

        # ---- build optimizer & scheduler -------------------------------------
        optimizer = self._build_optimizer(phase)
        scheduler = _build_cosine_schedule(
            optimizer, warmup_steps=pcfg.warmup_steps, max_steps=max_steps
        )
        loss_fn = self._build_loss(phase)

        # ---- dataloader ------------------------------------------------------
        dl_kwargs: dict[str, Any] = {
            "batch_size": pcfg.batch_size,
            "shuffle": True,
            "num_workers": self.config.data.num_workers,
            "pin_memory": True,
            "drop_last": True,
        }
        if dataloader_kwargs:
            dl_kwargs.update(dataloader_kwargs)
        train_loader = DataLoader(dataset, **dl_kwargs)

        eval_loader: DataLoader | None = None
        if eval_dataset is not None:
            eval_dl_kwargs = {**dl_kwargs, "shuffle": False, "drop_last": False}
            eval_loader = DataLoader(eval_dataset, **eval_dl_kwargs)

        # ---- prepare with accelerate -----------------------------------------
        self.model, optimizer, train_loader, scheduler = (
            self.accelerator.prepare(
                self.model, optimizer, train_loader, scheduler
            )
        )
        if eval_loader is not None:
            eval_loader = self.accelerator.prepare(eval_loader)

        # ---- resume from checkpoint ------------------------------------------
        if resume_from is not None:
            self.load_checkpoint(resume_from)
        else:
            self.global_step = 0

        # ---- W&B init --------------------------------------------------------
        self._init_wandb(phase)

        # ---- training loop ---------------------------------------------------
        self.model.train()
        running_loss = 0.0
        epoch = 0
        t_start = time.time()

        if phase == 3:
            assert isinstance(pcfg, Phase3Config)
            lr_display = f"enc={pcfg.lr_encoder},dec={pcfg.lr_decoder}"
        else:
            lr_display = str(pcfg.lr)

        logger.info(
            "Starting Phase %d training | max_steps=%d | grad_accum=%d | "
            "batch_size=%d | lr=%s",
            phase,
            max_steps,
            grad_accum,
            pcfg.batch_size,
            lr_display,
        )

        while self.global_step < max_steps:
            epoch += 1
            for batch in train_loader:
                with self.accelerator.accumulate(self.model):
                    loss_out = self._training_step(
                        batch, loss_fn=loss_fn, phase=phase
                    )
                    self.accelerator.backward(loss_out.total)

                    # Gradient clipping (on unscaled gradients)
                    if self.training_cfg.max_grad_norm > 0:
                        self.accelerator.clip_grad_norm_(
                            self.model.parameters(),
                            self.training_cfg.max_grad_norm,
                        )

                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()

                self.global_step += 1
                running_loss += loss_out.total.item()

                # ---- logging -------------------------------------------------
                if self.global_step % self.training_cfg.log_every == 0:
                    avg_loss = running_loss / self.training_cfg.log_every
                    elapsed = time.time() - t_start
                    lr_current = scheduler.get_last_lr()[0]
                    metrics: dict[str, float] = {
                        "train/loss": avg_loss,
                        "train/lr": lr_current,
                        "train/epoch": epoch,
                        "train/steps_per_sec": self.global_step / elapsed,
                    }
                    # Log component losses
                    for attr in (
                        "continuation",
                        "distill",
                        "answer",
                        "contrastive",
                        "diversity",
                    ):
                        val = getattr(loss_out, attr, None)
                        if val is not None:
                            metrics[f"train/{attr}_loss"] = val.item()

                    self._log_metrics(metrics, step=self.global_step)
                    if self.accelerator.is_main_process:
                        logger.info(
                            "step %d/%d  loss=%.4f  lr=%.2e",
                            self.global_step,
                            max_steps,
                            avg_loss,
                            lr_current,
                        )
                    running_loss = 0.0

                # ---- periodic validation -------------------------------------
                if (
                    eval_loader is not None
                    and self.global_step % self.training_cfg.eval_every == 0
                ):
                    eval_metrics = self._run_evaluation(
                        eval_loader, loss_fn=loss_fn, phase=phase
                    )
                    self._log_metrics(
                        {f"eval/{k}": v for k, v in eval_metrics.items()},
                        step=self.global_step,
                    )
                    self.model.train()

                # ---- checkpointing -------------------------------------------
                if self.global_step % self.training_cfg.save_every == 0:
                    ckpt_dir = os.path.join(
                        self.training_cfg.output_dir,
                        f"phase{phase}",
                        f"step_{self.global_step}",
                    )
                    self.save_checkpoint(ckpt_dir)

                if self.global_step >= max_steps:
                    break

        # ---- final checkpoint ------------------------------------------------
        final_dir = os.path.join(
            self.training_cfg.output_dir, f"phase{phase}", "final"
        )
        self.save_checkpoint(final_dir)

        # End W&B run
        self.accelerator.end_training()

        logger.info(
            "Phase %d training complete. %d steps in %.1f min.",
            phase,
            self.global_step,
            (time.time() - t_start) / 60,
        )

    # ------------------------------------------------------------------
    # Single training step
    # ------------------------------------------------------------------

    def _training_step(
        self,
        batch: dict[str, torch.Tensor],
        loss_fn: PhaseLoss,
        phase: int,
    ) -> PhaseLossOutput:
        """
        Execute one forward pass and compute the composite loss.

        Expected batch keys:
            - ``context_ids``: [B, N, P] or [B, L]
            - ``context_mask``: [B, N, P] or [B, L]
            - ``query_ids``: [B, Lq]
            - ``query_mask``: [B, Lq]
            - ``labels``: [B, Lq] (Phase 1) or [B, Ld] (Phase 2/3)
            - ``decoder_input_ids``: [B, Ld] (Phase 2/3, optional)
            - ``decoder_attention_mask``: [B, Ld] (Phase 2/3, optional)
            - ``teacher_logits``: [B, Lq, V] (Phase 1, optional)
            - ``positive_mask``: [B, M] (Phase 2/3, optional)
        """
        out: AdaMemOutput = self.model(
            context_ids=batch["context_ids"],
            context_mask=batch.get("context_mask"),
            query_ids=batch["query_ids"],
            query_mask=batch.get("query_mask"),
            decoder_input_ids=batch.get("decoder_input_ids"),
            decoder_attention_mask=batch.get("decoder_attention_mask"),
            labels=batch["labels"],
        )

        # Strip the K memory-prefix positions from logits so that the
        # sequence dimension aligns with batch["labels"].
        # out.logits is [B, K + Ld, V]; we need [B, Ld, V].
        K = out.memory_tokens.shape[1]
        logits = out.logits[:, K:, :]

        loss_out = loss_fn(
            logits=logits,
            labels=batch["labels"],
            teacher_logits=batch.get("teacher_logits"),
            cross_attn_weights=out.cross_attn_weights,
            positive_mask=batch.get("positive_mask"),
        )
        return loss_out

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    @torch.no_grad()
    def evaluate(
        self,
        dataset: Dataset,
        phase: int | None = None,
        dataloader_kwargs: dict[str, Any] | None = None,
    ) -> dict[str, float]:
        """
        Public evaluation entry point.

        Builds a DataLoader from *dataset*, prepares it with Accelerate,
        and runs the evaluation loop.

        Args:
            dataset: Evaluation dataset.
            phase: Training phase; defaults to ``self.training_cfg.phase``.
            dataloader_kwargs: Extra kwargs for ``DataLoader``.

        Returns:
            Dictionary of averaged metric values.
        """
        phase = phase or self.training_cfg.phase
        pcfg = self._phase_cfg(phase)
        loss_fn = self._build_loss(phase)

        dl_kwargs: dict[str, Any] = {
            "batch_size": pcfg.batch_size,
            "shuffle": False,
            "num_workers": self.config.data.num_workers,
            "pin_memory": True,
            "drop_last": False,
        }
        if dataloader_kwargs:
            dl_kwargs.update(dataloader_kwargs)

        loader = DataLoader(dataset, **dl_kwargs)
        loader = self.accelerator.prepare(loader)

        return self._run_evaluation(loader, loss_fn=loss_fn, phase=phase)

    @torch.no_grad()
    def _run_evaluation(
        self,
        data_loader: DataLoader,
        loss_fn: PhaseLoss,
        phase: int,
    ) -> dict[str, float]:
        """
        Internal evaluation loop over a prepared DataLoader.

        Args:
            data_loader: DataLoader (already wrapped by Accelerate).
            loss_fn: Composite loss function.
            phase: Training phase.

        Returns:
            Dictionary of averaged metric values.
        """
        self.model.eval()

        total_loss = 0.0
        component_sums: dict[str, float] = {}
        n_batches = 0

        for batch in data_loader:
            out: AdaMemOutput = self.model(
                context_ids=batch["context_ids"],
                context_mask=batch.get("context_mask"),
                query_ids=batch["query_ids"],
                query_mask=batch.get("query_mask"),
                decoder_input_ids=batch.get("decoder_input_ids"),
                decoder_attention_mask=batch.get("decoder_attention_mask"),
                labels=batch["labels"],
            )

            # Strip memory prefix (see _training_step for rationale)
            K = out.memory_tokens.shape[1]
            logits = out.logits[:, K:, :]

            loss_out = loss_fn(
                logits=logits,
                labels=batch["labels"],
                teacher_logits=batch.get("teacher_logits"),
                cross_attn_weights=out.cross_attn_weights,
                positive_mask=batch.get("positive_mask"),
            )

            total_loss += loss_out.total.item()
            for attr in (
                "continuation",
                "distill",
                "answer",
                "contrastive",
                "diversity",
            ):
                val = getattr(loss_out, attr, None)
                if val is not None:
                    component_sums[attr] = (
                        component_sums.get(attr, 0.0) + val.item()
                    )

            n_batches += 1

        n_batches = max(n_batches, 1)
        metrics: dict[str, float] = {"loss": total_loss / n_batches}
        for k, v in component_sums.items():
            metrics[f"{k}_loss"] = v / n_batches

        if self.accelerator.is_main_process:
            logger.info(
                "Eval @ step %d: %s",
                self.global_step,
                " | ".join(f"{k}={v:.4f}" for k, v in metrics.items()),
            )

        return metrics

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def save_checkpoint(self, path: str | Path) -> None:
        """
        Save a full training checkpoint.

        Uses Accelerate's ``save_state`` which handles unwrapping DDP
        wrappers and saving in a distributed-safe manner.
        """
        path = Path(path)
        self.accelerator.wait_for_everyone()

        if self.accelerator.is_main_process:
            path.mkdir(parents=True, exist_ok=True)
            logger.info("Saving checkpoint to %s", path)

        # save_state handles model + optimizer + scheduler + RNG states
        self.accelerator.save_state(str(path))

        # Also save our own metadata
        if self.accelerator.is_main_process:
            meta = {
                "global_step": self.global_step,
                "phase": self.training_cfg.phase,
            }
            torch.save(meta, path / "trainer_meta.pt")

    def load_checkpoint(self, path: str | Path) -> None:
        """
        Resume from a checkpoint saved by ``save_checkpoint``.

        Must be called *after* ``accelerator.prepare()`` -- i.e. typically
        invoked inside ``train()`` or by the caller after constructing the
        trainer.
        """
        path = Path(path)
        logger.info("Loading checkpoint from %s", path)
        self.accelerator.load_state(str(path))

        meta_path = path / "trainer_meta.pt"
        if meta_path.exists():
            meta = torch.load(meta_path, map_location="cpu", weights_only=True)
            self.global_step = meta.get("global_step", 0)
            logger.info(
                "Resumed at global_step=%d (phase=%s)",
                self.global_step,
                meta.get("phase"),
            )
