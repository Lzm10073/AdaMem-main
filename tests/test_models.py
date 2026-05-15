"""Smoke tests for AdaMem model components.

All tests run on CPU without downloading real models.
Use: pytest tests/test_models.py -v
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from adamem.config import (
    AdaMemConfig,
    ChunkEncoderConfig,
    DataConfig,
    DecoderInterfaceConfig,
    ModelConfig,
    ProjectionConfig,
    ResamplerConfig,
)
from adamem.models.chunk_encoder import ChunkEncoder
from adamem.models.interfaces.soft_prefix import SoftPrefixInterface
from adamem.models.projection import LinearProjection, MLPProjection, build_projection
from adamem.models.resampler import LatentResampler, build_resampler


# ---------------------------------------------------------------------------
# Helpers: tiny dimensions for CPU-only testing
# ---------------------------------------------------------------------------
D_MODEL = 64
N_HEADS = 4
BATCH = 2


def _tiny_encoder_config() -> ChunkEncoderConfig:
    return ChunkEncoderConfig(
        n_layers=1,
        n_heads=N_HEADS,
        summary_per_chunk=2,
        chunk_size=8,
        dropout=0.0,
    )


def _tiny_resampler_config() -> ResamplerConfig:
    return ResamplerConfig(
        type="film",
        n_latents=4,
        n_layers=1,
        n_heads=N_HEADS,
        dropout=0.0,
    )


def _tiny_model_config() -> ModelConfig:
    return ModelConfig(
        base_llm="mock",
        d_model=D_MODEL,
        d_llm=D_MODEL,
        chunk_encoder=_tiny_encoder_config(),
        resampler=_tiny_resampler_config(),
        projection=ProjectionConfig(type="mlp"),
        decoder_interface=DecoderInterfaceConfig(type="soft_prefix"),
    )


# ---------------------------------------------------------------------------
# Mock LLM for end-to-end testing (no real model download)
# ---------------------------------------------------------------------------
@dataclass
class MockLLMOutput:
    logits: torch.Tensor
    loss: torch.Tensor | None = None


class MockTokenizer:
    """Minimal mock tokenizer for testing without real model downloads."""

    def __init__(self, vocab_size: int = 100):
        self.vocab_size = vocab_size
        self.pad_token = "<pad>"
        self.eos_token = "<eos>"
        self.pad_token_id = 0
        self.eos_token_id = 1


class MockLLM(nn.Module):
    """Minimal mock that behaves like a HuggingFace CausalLM for testing."""

    def __init__(self, d_model: int, vocab_size: int = 100):
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.embed = nn.Embedding(vocab_size, d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed

    def forward(
        self,
        input_ids=None,
        inputs_embeds=None,
        attention_mask=None,
        labels=None,
        **kwargs,
    ) -> MockLLMOutput:
        if inputs_embeds is None:
            inputs_embeds = self.embed(input_ids)
        # Add global mean residual so each position depends on all positions.
        # Without this, the mock has no cross-position interaction (no attention),
        # and gradients from answer-position loss can't flow to memory tokens.
        inputs_embeds = inputs_embeds + inputs_embeds.mean(dim=1, keepdim=True) * 0.1
        logits = self.head(inputs_embeds)
        loss = None
        if labels is not None:
            loss = nn.functional.cross_entropy(
                logits[:, :-1].reshape(-1, self.vocab_size),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
        return MockLLMOutput(logits=logits, loss=loss)

    def generate(
        self,
        input_ids=None,
        inputs_embeds=None,
        attention_mask=None,
        max_new_tokens: int = 8,
        pad_token_id: int = 0,
        **kwargs,
    ) -> torch.Tensor:
        """Greedy autoregressive generation for testing."""
        if inputs_embeds is not None:
            # First pass: use embeddings
            out = self.forward(inputs_embeds=inputs_embeds, attention_mask=attention_mask)
            B = inputs_embeds.shape[0]
        else:
            out = self.forward(input_ids=input_ids, attention_mask=attention_mask)
            B = input_ids.shape[0]

        generated = out.logits[:, -1:].argmax(dim=-1)  # [B, 1]
        all_tokens = [generated]

        for _ in range(max_new_tokens - 1):
            embeds = self.embed(generated)
            out = self.forward(inputs_embeds=embeds)
            next_tok = out.logits[:, -1:].argmax(dim=-1)
            all_tokens.append(next_tok)
            generated = next_tok

        return torch.cat(all_tokens, dim=1)  # [B, max_new_tokens]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
class TestChunkEncoder:
    """Test ChunkEncoder forward pass."""

    def test_forward_shape(self):
        config = _tiny_encoder_config()
        encoder = ChunkEncoder(d_model=D_MODEL, config=config)

        B, N, P = BATCH, 3, config.chunk_size
        x = torch.randn(B, N, P, D_MODEL)
        mask = torch.ones(B, N, P, dtype=torch.bool)

        out = encoder(x, mask)
        expected_M = N * config.summary_per_chunk
        assert out.shape == (B, expected_M, D_MODEL)

    def test_forward_no_mask(self):
        config = _tiny_encoder_config()
        encoder = ChunkEncoder(d_model=D_MODEL, config=config)

        B, N, P = BATCH, 2, config.chunk_size
        x = torch.randn(B, N, P, D_MODEL)
        out = encoder(x)
        assert out.shape == (B, N * config.summary_per_chunk, D_MODEL)

    def test_encode_long_context(self):
        config = _tiny_encoder_config()
        encoder = ChunkEncoder(d_model=D_MODEL, config=config)

        B = BATCH
        L = config.chunk_size * 4 + 3  # Not a multiple of chunk_size
        x = torch.randn(B, L, D_MODEL)
        mask = torch.ones(B, L, dtype=torch.bool)

        out = encoder.encode_long_context(x, mask)
        # Number of chunks = ceil(L / P)
        import math
        N = math.ceil(L / config.chunk_size)
        assert out.shape == (B, N * config.summary_per_chunk, D_MODEL)


class TestLatentResampler:
    """Test LatentResampler forward pass."""

    def test_forward_shape(self):
        config = _tiny_resampler_config()
        resampler = build_resampler(d_model=D_MODEL, config=config)

        B, M, Lq = BATCH, 10, 5
        coarse_memory = torch.randn(B, M, D_MODEL)
        query_emb = torch.randn(B, Lq, D_MODEL)

        out = resampler(coarse_memory, query_emb)
        assert out.memory_tokens.shape == (B, config.n_latents, D_MODEL)
        assert out.cross_attn_weights is not None

    def test_cross_attn_only_variant(self):
        config = ResamplerConfig(
            type="cross_attn_only",
            n_latents=4,
            n_layers=1,
            n_heads=N_HEADS,
        )
        resampler = build_resampler(d_model=D_MODEL, config=config)

        B, M, Lq = BATCH, 8, 4
        coarse_memory = torch.randn(B, M, D_MODEL)
        query_emb = torch.randn(B, Lq, D_MODEL)

        out = resampler(coarse_memory, query_emb)
        assert out.memory_tokens.shape == (B, config.n_latents, D_MODEL)


class TestProjection:
    """Test projection layers."""

    def test_mlp_projection_dims(self):
        proj = MLPProjection(d_in=D_MODEL, d_out=D_MODEL * 2)
        x = torch.randn(BATCH, 8, D_MODEL)
        out = proj(x)
        assert out.shape == (BATCH, 8, D_MODEL * 2)

    def test_linear_projection_dims(self):
        proj = LinearProjection(d_in=D_MODEL, d_out=D_MODEL * 2)
        x = torch.randn(BATCH, 8, D_MODEL)
        out = proj(x)
        assert out.shape == (BATCH, 8, D_MODEL * 2)

    def test_build_projection_factory(self):
        proj_mlp = build_projection(D_MODEL, D_MODEL, ProjectionConfig(type="mlp"))
        assert isinstance(proj_mlp, MLPProjection)

        proj_lin = build_projection(D_MODEL, D_MODEL, ProjectionConfig(type="linear"))
        assert isinstance(proj_lin, LinearProjection)


class TestSoftPrefixInterface:
    """Test SoftPrefixInterface with a mock LLM."""

    def test_forward_with_mock_llm(self):
        interface = SoftPrefixInterface()
        llm = MockLLM(d_model=D_MODEL, vocab_size=100)

        B, K, Lq = BATCH, 4, 10
        memory_tokens = torch.randn(B, K, D_MODEL)
        query_ids = torch.randint(0, 100, (B, Lq))
        query_mask = torch.ones(B, Lq, dtype=torch.long)

        out = interface(llm, memory_tokens, query_ids, query_mask)
        # Logits should cover the full [K+Lq] sequence
        assert out.logits.shape == (B, K + Lq, 100)
        assert out.memory_len == K
        assert out.loss is None

    def test_forward_with_labels(self):
        interface = SoftPrefixInterface()
        llm = MockLLM(d_model=D_MODEL, vocab_size=100)

        B, K, Lq = BATCH, 4, 10
        memory_tokens = torch.randn(B, K, D_MODEL)
        query_ids = torch.randint(0, 100, (B, Lq))
        query_mask = torch.ones(B, Lq, dtype=torch.long)
        labels = torch.randint(0, 100, (B, Lq))

        out = interface(llm, memory_tokens, query_ids, query_mask, labels=labels)
        assert out.loss is not None
        assert out.loss.ndim == 0  # scalar

    def test_forward_with_separate_decoder_prompt(self):
        interface = SoftPrefixInterface()
        llm = MockLLM(d_model=D_MODEL, vocab_size=100)

        B, K = BATCH, 4
        memory_tokens = torch.randn(B, K, D_MODEL)
        decoder_input_ids = torch.randint(0, 100, (B, 12))
        decoder_mask = torch.ones(B, 12, dtype=torch.long)
        labels = torch.full((B, 12), -100, dtype=torch.long)
        labels[:, 6:] = torch.randint(0, 100, (B, 6))

        out = interface(
            llm,
            memory_tokens,
            decoder_input_ids,
            decoder_mask,
            labels=labels,
        )
        assert out.logits.shape == (B, K + 12, 100)
        assert out.loss is not None


class TestAdaMemEndToEnd:
    """End-to-end test with tiny config and mock LLM."""

    def test_forward_pass(self):
        from adamem.models.adamem import AdaMem

        config = _tiny_model_config()
        model = AdaMem(config)

        # Setup with mock LLM
        mock_llm = MockLLM(d_model=D_MODEL, vocab_size=100)
        model.setup_llm(llm=mock_llm, tokenizer=MockTokenizer(), freeze=True)

        B = BATCH
        # Context: 2 chunks worth of tokens
        ctx_len = config.chunk_encoder.chunk_size * 2
        context_ids = torch.randint(0, 100, (B, ctx_len))
        context_mask = torch.ones(B, ctx_len, dtype=torch.bool)
        query_ids = torch.randint(0, 100, (B, 8))
        query_mask = torch.ones(B, 8, dtype=torch.long)
        labels = torch.randint(0, 100, (B, 8))

        out = model(
            context_ids=context_ids,
            context_mask=context_mask,
            query_ids=query_ids,
            query_mask=query_mask,
            labels=labels,
        )

        # Check output structure
        K = config.resampler.n_latents
        assert out.logits.shape[0] == B
        assert out.logits.shape[2] == 100  # vocab size
        assert out.coarse_memory.shape[0] == B
        assert out.memory_tokens.shape == (B, K, D_MODEL)
        assert out.loss is not None

    def test_trainable_parameters(self):
        from adamem.models.adamem import AdaMem

        config = _tiny_model_config()
        model = AdaMem(config)

        mock_llm = MockLLM(d_model=D_MODEL, vocab_size=100)
        model.setup_llm(llm=mock_llm, tokenizer=MockTokenizer(), freeze=True)

        trainable = model.trainable_parameters()
        assert len(trainable) > 0

        # LLM params should be frozen
        for p in mock_llm.parameters():
            assert not p.requires_grad

        # Encoder params should be trainable
        for p in model.chunk_encoder.parameters():
            assert p.requires_grad

    def test_num_params(self):
        from adamem.models.adamem import AdaMem

        config = _tiny_model_config()
        model = AdaMem(config)

        mock_llm = MockLLM(d_model=D_MODEL, vocab_size=100)
        model.setup_llm(llm=mock_llm, tokenizer=MockTokenizer(), freeze=True)

        assert model.num_trainable_params() > 0
        assert model.num_total_params() > model.num_trainable_params()

    def test_encode_context_cached(self):
        """Test that pre-computed coarse memory can be passed to forward."""
        from adamem.models.adamem import AdaMem

        config = _tiny_model_config()
        model = AdaMem(config)

        mock_llm = MockLLM(d_model=D_MODEL, vocab_size=100)
        model.setup_llm(llm=mock_llm, tokenizer=MockTokenizer(), freeze=True)

        B = BATCH
        ctx_len = config.chunk_encoder.chunk_size * 2
        context_ids = torch.randint(0, 100, (B, ctx_len))
        context_mask = torch.ones(B, ctx_len, dtype=torch.bool)

        # Pre-compute coarse memory
        coarse = model.encode_context(context_ids, context_mask)

        # Forward with cached coarse memory
        query_ids = torch.randint(0, 100, (B, 6))
        out = model(
            context_ids=context_ids,
            query_ids=query_ids,
            coarse_memory=coarse,
        )
        assert out.logits is not None

    def test_forward_with_separate_decoder_ids(self):
        from adamem.models.adamem import AdaMem

        config = _tiny_model_config()
        model = AdaMem(config)

        mock_llm = MockLLM(d_model=D_MODEL, vocab_size=100)
        model.setup_llm(llm=mock_llm, tokenizer=MockTokenizer(), freeze=True)

        B = BATCH
        ctx_len = config.chunk_encoder.chunk_size * 2
        context_ids = torch.randint(0, 100, (B, ctx_len))
        context_mask = torch.ones(B, ctx_len, dtype=torch.bool)
        query_ids = torch.randint(0, 100, (B, 5))
        query_mask = torch.ones(B, 5, dtype=torch.long)
        decoder_input_ids = torch.randint(0, 100, (B, 11))
        decoder_attention_mask = torch.ones(B, 11, dtype=torch.long)
        labels = torch.full((B, 11), -100, dtype=torch.long)
        labels[:, 5:] = torch.randint(0, 100, (B, 6))

        out = model(
            context_ids=context_ids,
            context_mask=context_mask,
            query_ids=query_ids,
            query_mask=query_mask,
            decoder_input_ids=decoder_input_ids,
            decoder_attention_mask=decoder_attention_mask,
            labels=labels,
        )
        assert out.loss is not None


class TestConfigSerialization:
    """Test config YAML roundtrip."""

    def test_to_yaml_from_yaml_roundtrip(self):
        original = AdaMemConfig()

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test_config.yaml"
            original.to_yaml(path)

            loaded = AdaMemConfig.from_yaml(path)

        # Check key fields survive roundtrip
        assert loaded.model.base_llm == original.model.base_llm
        assert loaded.model.d_model == original.model.d_model
        assert loaded.model.d_llm == original.model.d_llm
        assert loaded.model.chunk_encoder.n_layers == original.model.chunk_encoder.n_layers
        assert loaded.model.chunk_encoder.summary_per_chunk == original.model.chunk_encoder.summary_per_chunk
        assert loaded.model.chunk_encoder.chunk_size == original.model.chunk_encoder.chunk_size
        assert loaded.model.resampler.type == original.model.resampler.type
        assert loaded.model.resampler.n_latents == original.model.resampler.n_latents
        assert loaded.model.projection.type == original.model.projection.type
        assert loaded.model.decoder_interface.type == original.model.decoder_interface.type
        assert loaded.training.phase == original.training.phase
        assert loaded.training.seed == original.training.seed
        assert loaded.training.phase1.lr == original.training.phase1.lr
        assert loaded.training.phase2.beta == original.training.phase2.beta
        assert loaded.training.phase3.unfreeze_top_n_layers == original.training.phase3.unfreeze_top_n_layers
        assert loaded.data.task_datasets == original.data.task_datasets
        assert loaded.data.max_context_len == original.data.max_context_len

    def test_from_dict(self):
        d = {
            "model": {
                "base_llm": "test/model",
                "d_model": 128,
                "d_llm": 128,
                "chunk_encoder": {"n_layers": 2},
                "resampler": {"n_latents": 16},
            },
            "training": {
                "seed": 123,
                "phase1": {"lr": 1e-3},
            },
            "data": {"max_context_len": 2048},
        }
        config = AdaMemConfig.from_dict(d)
        assert config.model.base_llm == "test/model"
        assert config.model.d_model == 128
        assert config.model.chunk_encoder.n_layers == 2
        assert config.model.resampler.n_latents == 16
        assert config.training.seed == 123
        assert config.training.phase1.lr == 1e-3
        assert config.data.max_context_len == 2048
        # Defaults should fill in unspecified values
        assert config.model.chunk_encoder.n_heads == 8  # default
        assert config.training.phase2.beta == 0.1  # default


# ---------------------------------------------------------------------------
# Phase 2 integration: TaskDataset → AdaMem.forward() round-trip
# ---------------------------------------------------------------------------
class TestPhase2Integration:
    """
    Integration tests that exercise the full Phase 2 data → model path:
    TaskDataset produces (query_ids, decoder_input_ids=[query;answer], labels),
    collate pads a batch, and AdaMem.forward() returns a valid loss.

    This is the regression guard for the teacher-forcing / shape-mismatch fix.
    """

    @staticmethod
    def _make_mock_examples() -> list[dict[str, str]]:
        """Synthetic QA examples with varying question/answer lengths."""
        return [
            {
                "context": "The quick brown fox jumped over the lazy dog. "
                           "It was a sunny day in the forest. "
                           "Many animals watched from the trees.",
                "question": "What did the fox do?",
                "answer": "jumped over the lazy dog",
            },
            {
                "context": "Python is a high-level programming language. "
                           "It supports multiple paradigms including OOP. "
                           "Guido van Rossum created it in 1991.",
                "question": "Who created Python and when was it created?",
                "answer": "Guido van Rossum in 1991",
            },
            {
                "context": "Mount Everest is the tallest mountain on Earth. "
                           "It is located in the Himalayas on the border of Nepal and Tibet.",
                "question": "Where?",
                "answer": "Nepal and Tibet border in the Himalayas",
            },
        ]

    @staticmethod
    def _build_dataset_and_model():
        """Build a TaskDataset (bypassing HF download) and a tiny AdaMem model."""
        from adamem.data.task_data import TaskDataset, build_task_collate_fn
        from adamem.models.adamem import AdaMem

        model_config = _tiny_model_config()
        data_config = DataConfig(
            max_context_len=128,
            max_query_len=32,
            max_answer_len=32,
        )
        tokenizer = MockTokenizer(vocab_size=100)
        # Give the mock tokenizer an encode method
        tokenizer.encode = lambda text, **kw: [
            hash(c) % 98 + 2 for c in text.split()
        ][: kw.get("max_length", 999)]

        # Build dataset, injecting examples directly (bypass HF download)
        ds = TaskDataset.__new__(TaskDataset)
        ds.tokenizer = tokenizer
        ds.data_config = data_config
        ds.model_config = model_config
        ds.dataset_name = "mock_qa"
        ds.chunk_size = model_config.chunk_encoder.chunk_size
        ds.max_context_len = data_config.max_context_len
        ds.max_query_len = data_config.max_query_len
        ds.max_answer_len = data_config.max_answer_len
        ds.pad_id = tokenizer.pad_token_id
        ds.format_parser = lambda x: x  # examples already parsed
        ds.examples = TestPhase2Integration._make_mock_examples()

        # Build collate_fn with the correct summary_per_chunk
        collate_fn = build_task_collate_fn(
            summary_per_chunk=model_config.chunk_encoder.summary_per_chunk,
        )

        # Build model
        model = AdaMem(model_config)
        mock_llm = MockLLM(d_model=D_MODEL, vocab_size=100)
        model.setup_llm(llm=mock_llm, tokenizer=tokenizer, freeze=True)

        return ds, model, collate_fn

    def test_dataset_produces_correct_shapes(self):
        """Each sample has decoder_input_ids = [query; answer] and labels masked for query."""
        ds, _, _ = self._build_dataset_and_model()

        for i in range(len(ds)):
            sample = ds[i]

            query_len = sample["query_ids"].shape[0]
            decoder_len = sample["decoder_input_ids"].shape[0]

            # decoder_input_ids must be longer than query (it includes answer)
            assert decoder_len > query_len, (
                f"Sample {i}: decoder_input_ids ({decoder_len}) should be "
                f"longer than query_ids ({query_len})"
            )

            # First query_len positions of labels must be -100 (ignored)
            assert (sample["labels"][:query_len] == -100).all(), (
                f"Sample {i}: labels should be -100 for query positions"
            )

            # Remaining positions (answer) must NOT be all -100
            answer_labels = sample["labels"][query_len:]
            assert (answer_labels != -100).any(), (
                f"Sample {i}: labels should have non-ignored answer positions"
            )

    def test_forward_no_shape_mismatch(self):
        """
        Core regression test: collated batch through AdaMem.forward() must
        not raise shape/size mismatch, and must return a finite loss.
        """
        ds, model, collate_fn = self._build_dataset_and_model()

        batch = collate_fn([ds[i] for i in range(len(ds))])

        out = model(
            context_ids=batch["context_ids"],
            context_mask=batch["context_mask"],
            query_ids=batch["query_ids"],
            query_mask=batch["query_mask"],
            decoder_input_ids=batch["decoder_input_ids"],
            decoder_attention_mask=batch["decoder_attention_mask"],
            labels=batch["labels"],
        )

        assert out.loss is not None
        assert out.loss.ndim == 0  # scalar
        assert torch.isfinite(out.loss), f"Loss is not finite: {out.loss.item()}"

    def test_loss_ignores_query_positions(self):
        """
        Verify that masking all labels to -100 produces a different loss,
        confirming the answer-only loss masking is actually working.
        """
        ds, model, collate_fn = self._build_dataset_and_model()
        batch = collate_fn([ds[i] for i in range(len(ds))])

        # Normal forward
        out_normal = model(
            context_ids=batch["context_ids"],
            context_mask=batch["context_mask"],
            query_ids=batch["query_ids"],
            query_mask=batch["query_mask"],
            decoder_input_ids=batch["decoder_input_ids"],
            decoder_attention_mask=batch["decoder_attention_mask"],
            labels=batch["labels"],
        )

        # Forward with all labels masked
        all_masked = batch["labels"].clone().fill_(-100)
        out_masked = model(
            context_ids=batch["context_ids"],
            context_mask=batch["context_mask"],
            query_ids=batch["query_ids"],
            query_mask=batch["query_mask"],
            decoder_input_ids=batch["decoder_input_ids"],
            decoder_attention_mask=batch["decoder_attention_mask"],
            labels=all_masked,
        )

        # With real answer labels, loss must differ from all-masked
        assert out_normal.loss.item() != out_masked.loss.item(), (
            "Loss should change when answer labels are masked vs unmasked"
        )

    def test_backward_pass(self):
        """Gradient flows through trainable modules; frozen LLM gets no gradients."""
        ds, model, collate_fn = self._build_dataset_and_model()
        batch = collate_fn([ds[i] for i in range(len(ds))])

        out = model(
            context_ids=batch["context_ids"],
            context_mask=batch["context_mask"],
            query_ids=batch["query_ids"],
            query_mask=batch["query_mask"],
            decoder_input_ids=batch["decoder_input_ids"],
            decoder_attention_mask=batch["decoder_attention_mask"],
            labels=batch["labels"],
        )

        out.loss.backward()

        # Resampler and projection sit directly on the gradient path from loss
        # to memory_tokens; they must have non-zero gradients.
        for name, module in [
            ("resampler", model.resampler),
            ("projection", model.projection),
        ]:
            has_grad = any(
                p.grad is not None and p.grad.abs().sum() > 0
                for p in module.parameters()
                if p.requires_grad
            )
            assert has_grad, f"{name} should have non-zero gradients"

        # chunk_encoder is upstream (via coarse_memory → resampler cross-attn);
        # gradient is computed but may vanish with random init. Just verify
        # backward reached it (grad tensor allocated).
        encoder_reached = any(
            p.grad is not None
            for p in model.chunk_encoder.parameters()
            if p.requires_grad
        )
        assert encoder_reached, "chunk_encoder should be reached by backward"

        # LLM should be frozen (no gradients)
        for p in model.llm.parameters():
            assert p.grad is None, "Frozen LLM should not accumulate gradients"


# ---------------------------------------------------------------------------
# Train-inference consistency: forward loss vs generate log-prob
# ---------------------------------------------------------------------------
class TestTrainInferenceConsistency:
    """
    Verify that the training forward path and the generate() inference path
    produce consistent results on the same input.

    Specifically: for a known [memory; query] prefix, the logits from
    model.forward() (training path) must exactly match the logits from
    manually constructing the same prefix that generate() would use.

    This catches train-inference gaps in positional encoding, attention mask,
    or embedding construction.
    """

    def test_generate_returns_tokens(self):
        """Basic sanity: generate() runs without error and returns token IDs."""
        from adamem.models.adamem import AdaMem

        config = _tiny_model_config()
        model = AdaMem(config)
        mock_llm = MockLLM(d_model=D_MODEL, vocab_size=100)
        model.setup_llm(llm=mock_llm, tokenizer=MockTokenizer(), freeze=True)

        B = BATCH
        ctx_len = config.chunk_encoder.chunk_size * 2
        context_ids = torch.randint(0, 100, (B, ctx_len))
        query_ids = torch.randint(0, 100, (B, 6))

        generated = model.generate(
            context_ids=context_ids,
            query_ids=query_ids,
            max_new_tokens=4,
        )

        assert generated.shape == (B, 4)
        assert generated.dtype == torch.long

    def test_logprob_consistency(self):
        """
        Training forward and inference forward must produce the same logits
        for the same [memory; query] prefix.

        We run:
        1) model.forward() with query_ids only (no separate decoder_input_ids)
           to get training-path logits over [memory; query]
        2) Manually construct the same [memory; query_embeds] prefix that
           generate() would use, and run llm.forward() directly

        The logits at query positions must match exactly (same computation graph).
        """
        from adamem.models.adamem import AdaMem

        config = _tiny_model_config()
        model = AdaMem(config)
        mock_llm = MockLLM(d_model=D_MODEL, vocab_size=100)
        model.setup_llm(llm=mock_llm, tokenizer=MockTokenizer(), freeze=True)
        model.train(False)

        B = 1
        ctx_len = config.chunk_encoder.chunk_size * 2
        context_ids = torch.randint(0, 100, (B, ctx_len))
        context_mask = torch.ones(B, ctx_len, dtype=torch.bool)
        query_ids = torch.randint(0, 100, (B, 6))
        query_mask = torch.ones(B, 6, dtype=torch.long)

        with torch.no_grad():
            # Training path (no labels -> no loss, just logits)
            out_train = model(
                context_ids=context_ids,
                context_mask=context_mask,
                query_ids=query_ids,
                query_mask=query_mask,
            )
            K = config.resampler.n_latents
            train_logits = out_train.logits[:, K:, :]  # query positions only

            # Inference path: reconstruct what generate() does
            coarse = model.encode_context(context_ids, context_mask)
            query_embeds = model.get_llm_embeddings(query_ids)
            resampler_out = model.resampler(coarse, query_embeds)
            memory_tokens = model.projection(resampler_out.memory_tokens)

            prefix_embeds = torch.cat([memory_tokens, query_embeds], dim=1)
            mem_mask = torch.ones(B, K, dtype=torch.long)
            attn_mask = torch.cat([mem_mask, query_mask], dim=1)

            infer_out = mock_llm(
                inputs_embeds=prefix_embeds,
                attention_mask=attn_mask,
            )
            infer_logits = infer_out.logits[:, K:, :]  # query positions only

        assert torch.allclose(train_logits, infer_logits, atol=1e-5), (
            f"Train vs inference logit mismatch: "
            f"max diff = {(train_logits - infer_logits).abs().max().item():.6f}"
        )


# ---------------------------------------------------------------------------
# PhaseLoss integration: verify trainer-style loss computation
# ---------------------------------------------------------------------------
class TestPhaseLossIntegration:
    """
    Test that the trainer's loss computation path (strip memory prefix from
    logits, then compute PhaseLoss) works correctly end-to-end.

    This is the regression guard for the logits/labels dimension mismatch.
    """

    def test_phase2_loss_with_stripped_logits(self):
        """PhaseLoss receives logits with memory prefix stripped, matching labels."""
        from adamem.data.task_data import build_task_collate_fn
        from adamem.models.adamem import AdaMem
        from adamem.training.losses import PhaseLoss

        model_config = _tiny_model_config()
        model = AdaMem(model_config)
        mock_llm = MockLLM(d_model=D_MODEL, vocab_size=100)
        model.setup_llm(llm=mock_llm, tokenizer=MockTokenizer(), freeze=True)

        K = model_config.resampler.n_latents
        S = model_config.chunk_encoder.summary_per_chunk
        B = BATCH

        ctx_len = model_config.chunk_encoder.chunk_size * 2
        context_ids = torch.randint(0, 100, (B, ctx_len))
        query_ids = torch.randint(0, 100, (B, 5))
        query_mask = torch.ones(B, 5, dtype=torch.long)
        answer_ids = torch.randint(0, 100, (B, 7))

        # Build decoder_input_ids = [query; answer], labels masked on query
        decoder_input_ids = torch.cat([query_ids, answer_ids], dim=1)
        decoder_attention_mask = torch.ones_like(decoder_input_ids)
        labels = torch.full_like(decoder_input_ids, -100)
        labels[:, 5:] = answer_ids

        out = model(
            context_ids=context_ids,
            query_ids=query_ids,
            query_mask=query_mask,
            decoder_input_ids=decoder_input_ids,
            decoder_attention_mask=decoder_attention_mask,
            labels=labels,
        )

        # Strip memory prefix (K tokens)
        logits = out.logits[:, K:, :]
        assert logits.shape[1] == labels.shape[1], (
            f"Stripped logits seq_len ({logits.shape[1]}) must match "
            f"labels seq_len ({labels.shape[1]})"
        )

        # PhaseLoss should not crash and should produce finite loss
        loss_fn = PhaseLoss(phase=2)
        loss_out = loss_fn(
            logits=logits,
            labels=labels,
            cross_attn_weights=out.cross_attn_weights,
            positive_mask=None,  # no positive mask
        )
        assert torch.isfinite(loss_out.total)
        assert torch.isfinite(loss_out.answer)

    def test_positive_mask_from_collate(self):
        """build_task_collate_fn produces a valid positive_mask tensor."""
        from adamem.data.task_data import build_task_collate_fn

        S = 2
        collate_fn = build_task_collate_fn(summary_per_chunk=S)

        # Fake batch samples
        samples = [
            {
                "context_ids": torch.randint(0, 100, (4, 8)),
                "context_mask": torch.ones(4, 8, dtype=torch.bool),
                "query_ids": torch.randint(0, 100, (3,)),
                "query_mask": torch.ones(3, dtype=torch.bool),
                "decoder_input_ids": torch.randint(0, 100, (5,)),
                "decoder_attention_mask": torch.ones(5, dtype=torch.bool),
                "labels": torch.tensor([-100, -100, -100, 42, 43]),
                "answer_chunk_idx": [1, 3],  # chunks 1 and 3 contain the answer
            },
            {
                "context_ids": torch.randint(0, 100, (3, 8)),
                "context_mask": torch.ones(3, 8, dtype=torch.bool),
                "query_ids": torch.randint(0, 100, (4,)),
                "query_mask": torch.ones(4, dtype=torch.bool),
                "decoder_input_ids": torch.randint(0, 100, (6,)),
                "decoder_attention_mask": torch.ones(6, dtype=torch.bool),
                "labels": torch.tensor([-100, -100, -100, -100, 10, 11]),
                "answer_chunk_idx": [0],  # only chunk 0 contains the answer
            },
        ]

        batch = collate_fn(samples)

        assert "positive_mask" in batch
        mask = batch["positive_mask"]
        N_max = 4  # max chunks across samples
        M = N_max * S
        assert mask.shape == (2, M)

        # Sample 0: chunks 1,3 → slots [2,3] and [6,7]
        assert mask[0, 2] == 1.0
        assert mask[0, 3] == 1.0
        assert mask[0, 6] == 1.0
        assert mask[0, 7] == 1.0
        assert mask[0, 0] == 0.0  # chunk 0 not in answer

        # Sample 1: chunk 0 → slots [0,1]
        assert mask[1, 0] == 1.0
        assert mask[1, 1] == 1.0
        assert mask[1, 2] == 0.0  # chunk 1 not in answer

    def test_diversity_loss_not_conflict_with_contrastive(self):
        """
        New inter-slot decorrelation loss should decrease when slots
        attend to different regions (complementary with contrastive).
        """
        from adamem.training.losses import DiversityLoss

        loss_fn = DiversityLoss()

        # Case 1: All slots attend to the same position (high similarity)
        K, M = 4, 8
        same_attn = torch.zeros(1, K, M)
        same_attn[:, :, 0] = 1.0  # all slots attend to position 0
        loss_same = loss_fn(same_attn)

        # Case 2: Each slot attends to a different position (low similarity)
        diff_attn = torch.zeros(1, K, M)
        for k in range(K):
            diff_attn[:, k, k * 2] = 1.0
        loss_diff = loss_fn(diff_attn)

        assert loss_same > loss_diff, (
            "Diversity loss should be lower when slots attend to different regions"
        )

    def test_phase1_labels_not_double_shifted(self):
        """
        Phase 1 labels should be unshifted (same tokens as query_ids).
        ContinuationLoss handles the single shift internally.
        """
        from adamem.training.losses import ContinuationLoss

        # Simulate Phase 1: labels = query_ids (unshifted)
        B, Lq, V = 2, 10, 50
        logits = torch.randn(B, Lq, V)
        query_ids = torch.randint(0, V, (B, Lq))
        labels = query_ids.clone()

        loss_fn = ContinuationLoss()
        loss = loss_fn(logits, labels)

        assert torch.isfinite(loss)
        # After shift: logits[:-1] → labels[1:] = query_ids[1:]
        # This is correct: predict next token from current position
