"""Loss functions for AdaMem multi-phase training."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Phase 1 losses
# ---------------------------------------------------------------------------


class ContinuationLoss(nn.Module):
    """
    Standard next-token NLL on continuation tokens.

    The model produces logits from [memory_prefix; query], and we compute
    cross-entropy on the continuation/answer positions.  Positions with
    label == ``ignore_index`` are masked out (e.g. the memory prefix).
    """

    def __init__(self, ignore_index: int = -100):
        super().__init__()
        self.ignore_index = ignore_index

    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            logits: [B, L, V] — model output logits (full sequence including
                    memory prefix positions).
            labels: [B, L] — target token IDs.  Use ``ignore_index`` for
                    positions that should not contribute to the loss (e.g.
                    memory prefix, query tokens).

        Returns:
            Scalar cross-entropy loss averaged over non-ignored positions.
        """
        # Shift: predict next token from current position
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()

        return F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=self.ignore_index,
        )


class TeacherDistillLoss(nn.Module):
    """
    KL-divergence distillation loss between a teacher (full-context LLM) and
    a student (memory-compressed model).

    Computes KL(softmax(teacher/T) || softmax(student/T)) with temperature
    scaling, following standard knowledge-distillation practice.
    """

    def __init__(self, temperature: float = 2.0, ignore_index: int = -100):
        super().__init__()
        self.temperature = temperature
        self.ignore_index = ignore_index

    def forward(
        self,
        teacher_logits: torch.Tensor,
        student_logits: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            teacher_logits: [B, L, V] — logits from the full-context teacher.
            student_logits: [B, L, V] — logits from the memory-compressed student.
            labels: [B, L] — optional.  If provided, positions where
                    ``label == ignore_index`` are excluded from the KL computation.

        Returns:
            Scalar KL-divergence loss (scaled by T^2 so gradients are on the
            same scale as the NLL loss).
        """
        T = self.temperature

        teacher_log_probs = F.log_softmax(teacher_logits / T, dim=-1)
        student_log_probs = F.log_softmax(student_logits / T, dim=-1)

        # KL(P_teacher || P_student) = sum P_teacher * (log P_teacher - log P_student)
        # Using F.kl_div which expects (log Q, log P) when log_target=True and
        # computes sum P * (log P - log Q).
        kl = F.kl_div(
            student_log_probs,
            teacher_log_probs,
            log_target=True,
            reduction="none",
        )  # [B, L, V]
        kl = kl.sum(dim=-1)  # [B, L]

        # Mask out ignored positions
        if labels is not None:
            mask = labels != self.ignore_index  # [B, L]
            kl = kl * mask.float()
            n_valid = mask.sum().clamp(min=1)
            kl = kl.sum() / n_valid
        else:
            kl = kl.mean()

        # Scale by T^2 to match gradient magnitudes with cross-entropy
        return kl * (T ** 2)


# ---------------------------------------------------------------------------
# Phase 2 losses
# ---------------------------------------------------------------------------


class AnswerNLLLoss(nn.Module):
    """
    NLL on answer tokens only (Phase 2 / QA fine-tuning).

    Functionally identical to ``ContinuationLoss`` but kept as a separate
    module for clarity in phase configs.  Labels should have ``ignore_index``
    at every non-answer position (context, memory prefix, query).
    """

    def __init__(self, ignore_index: int = -100):
        super().__init__()
        self.ignore_index = ignore_index

    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            logits: [B, L, V] — model output logits.
            labels: [B, L] — target IDs with ``ignore_index`` everywhere
                    except answer positions.

        Returns:
            Scalar NLL loss averaged over answer tokens.
        """
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()

        return F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=self.ignore_index,
        )


class ContrastiveLoss(nn.Module):
    """
    InfoNCE contrastive loss over resampler cross-attention weights.

    For a given query, the resampler's cross-attention weights over coarse
    memory should concentrate on chunks that contain relevant information.

    Positives: memory slots corresponding to chunks that contain answer spans.
    Negatives: all other memory slots.

    The loss uses the *mean* cross-attention weight (across latent slots K)
    for each memory position as the similarity score, then applies InfoNCE.
    """

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        cross_attn_weights: torch.Tensor,
        positive_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            cross_attn_weights: [B, K, M] — attention weights from the
                resampler's last cross-attention layer.
            positive_mask: [B, M] — binary mask indicating which memory slots
                correspond to chunks containing answer-relevant content.
                Must have at least one positive per sample.

        Returns:
            Scalar InfoNCE loss.
        """
        # Average attention across latent slots → per-memory-position score
        # [B, K, M] → [B, M]
        scores = cross_attn_weights.mean(dim=1) / self.temperature

        # For numerical stability, subtract max
        scores = scores - scores.max(dim=-1, keepdim=True).values.detach()

        # Log-sum-exp over all positions (denominator)
        log_sum_exp = torch.logsumexp(scores, dim=-1)  # [B]

        # Mean log-score of positive positions (numerator)
        positive_mask_f = positive_mask.float()
        n_pos = positive_mask_f.sum(dim=-1).clamp(min=1)  # [B]
        pos_scores = (scores * positive_mask_f).sum(dim=-1) / n_pos  # [B]

        loss = log_sum_exp - pos_scores  # [B]
        return loss.mean()


class DiversityLoss(nn.Module):
    """
    Inter-slot decorrelation loss on cross-attention weights.

    Encourages different latent slots to attend to different memory regions
    by penalizing pairwise cosine similarity between slot attention
    distributions.

    Unlike per-slot entropy maximization, this does *not* conflict with the
    contrastive loss (which wants individual slots to concentrate on
    answer-containing chunks).  Instead it only pushes different slots apart
    so they cover distinct regions of the coarse memory.
    """

    def __init__(self, eps: float = 1e-8):
        super().__init__()
        # eps kept for backward-compatible constructor signature
        self.eps = eps

    def forward(
        self,
        cross_attn_weights: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            cross_attn_weights: [B, K, M] — attention weights (should sum
                to 1 along M for each (B, K) slice, as output by softmax in
                MultiheadAttention).

        Returns:
            Scalar loss: mean off-diagonal cosine similarity between slots.
            Minimizing this encourages each slot to attend to distinct
            memory regions.
        """
        # Normalize each slot's attention distribution to a unit vector
        w_norm = F.normalize(cross_attn_weights, p=2, dim=-1)  # [B, K, M]

        # Pairwise cosine similarity between slots
        sim = torch.bmm(w_norm, w_norm.transpose(1, 2))  # [B, K, K]

        # Exclude self-similarity (diagonal)
        K = cross_attn_weights.shape[1]
        mask = ~torch.eye(K, dtype=torch.bool, device=cross_attn_weights.device)

        # Mean off-diagonal similarity (minimize → slots become dissimilar)
        return sim[:, mask].mean()


# ---------------------------------------------------------------------------
# Composite phase loss
# ---------------------------------------------------------------------------


@dataclass
class PhaseLossOutput:
    """Itemized loss breakdown for logging."""

    total: torch.Tensor
    continuation: torch.Tensor | None = None
    distill: torch.Tensor | None = None
    answer: torch.Tensor | None = None
    contrastive: torch.Tensor | None = None
    diversity: torch.Tensor | None = None


class PhaseLoss(nn.Module):
    """
    Composite loss that combines individual losses based on training phase.

    Phase 1: L_continuation + alpha * L_teacher_distill
    Phase 2: L_answer + beta * L_contrastive + gamma * L_diversity
    Phase 3: Same as Phase 2 but with unfrozen decoder (handled externally)
    """

    def __init__(
        self,
        phase: int,
        alpha: float = 0.5,
        beta: float = 0.1,
        gamma: float = 0.01,
        distill_temperature: float = 2.0,
        contrastive_temperature: float = 0.07,
        ignore_index: int = -100,
    ):
        super().__init__()
        self.phase = phase
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

        if phase == 1:
            self.continuation_loss = ContinuationLoss(ignore_index=ignore_index)
            self.distill_loss = TeacherDistillLoss(
                temperature=distill_temperature, ignore_index=ignore_index
            )
        elif phase in (2, 3):
            self.answer_loss = AnswerNLLLoss(ignore_index=ignore_index)
            self.contrastive_loss = ContrastiveLoss(
                temperature=contrastive_temperature
            )
            self.diversity_loss = DiversityLoss()
        else:
            raise ValueError(f"Unknown training phase: {phase}")

    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        teacher_logits: torch.Tensor | None = None,
        cross_attn_weights: torch.Tensor | None = None,
        positive_mask: torch.Tensor | None = None,
    ) -> PhaseLossOutput:
        """
        Compute composite loss for the current training phase.

        Args:
            logits: [B, L, V] — student/model logits.
            labels: [B, L] — target token IDs.
            teacher_logits: [B, L, V] — teacher logits (Phase 1 only).
            cross_attn_weights: [B, K, M] — resampler attention weights
                (Phase 2/3 only).
            positive_mask: [B, M] — answer-chunk mask (Phase 2/3 only).

        Returns:
            PhaseLossOutput with total loss and per-component breakdown.
        """
        if self.phase == 1:
            l_cont = self.continuation_loss(logits, labels)
            l_distill = torch.tensor(0.0, device=logits.device)
            if teacher_logits is not None:
                l_distill = self.distill_loss(teacher_logits, logits, labels)

            total = l_cont + self.alpha * l_distill
            return PhaseLossOutput(
                total=total,
                continuation=l_cont,
                distill=l_distill,
            )

        else:  # phase 2 or 3
            l_answer = self.answer_loss(logits, labels)

            l_contrastive = torch.tensor(0.0, device=logits.device)
            if cross_attn_weights is not None and positive_mask is not None:
                l_contrastive = self.contrastive_loss(
                    cross_attn_weights, positive_mask
                )

            l_diversity = torch.tensor(0.0, device=logits.device)
            if cross_attn_weights is not None:
                l_diversity = self.diversity_loss(cross_attn_weights)

            total = (
                l_answer
                + self.beta * l_contrastive
                + self.gamma * l_diversity
            )
            return PhaseLossOutput(
                total=total,
                answer=l_answer,
                contrastive=l_contrastive,
                diversity=l_diversity,
            )
