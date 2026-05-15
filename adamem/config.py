"""Configuration dataclasses for AdaMem."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import yaml


@dataclass
class ChunkEncoderConfig:
    """Stage A: Chunk Encoder configuration."""

    n_layers: int = 4
    n_heads: int = 8
    summary_per_chunk: int = 2  # S: summary states per chunk
    chunk_size: int = 256  # P: tokens per chunk
    dropout: float = 0.0
    # If set, initialize encoder layers from first N layers of the base LLM
    init_from_llm_layers: int | None = None


@dataclass
class ResamplerConfig:
    """Stage B: Latent Resampler configuration."""

    type: Literal["film", "cross_attn_only"] = "film"
    n_latents: int = 32  # K: number of output memory tokens
    n_layers: int = 2
    n_heads: int = 8
    dropout: float = 0.0


@dataclass
class ProjectionConfig:
    """Projection from encoder dim to LLM dim."""

    type: Literal["linear", "mlp"] = "mlp"
    # Dimensions inferred from encoder/LLM at runtime


@dataclass
class DecoderInterfaceConfig:
    """How memory tokens are injected into the decoder LLM."""

    type: Literal["soft_prefix", "prefix_kv"] = "soft_prefix"
    # For prefix_kv: which LLM layers to inject into
    inject_layers: list[int] = field(default_factory=lambda: [0, 1, 2, 3])


@dataclass
class ModelConfig:
    """Full AdaMem model configuration."""

    base_llm: str = "Qwen/Qwen2.5-0.5B"
    d_model: int = 896  # Encoder hidden dim (Qwen2.5-0.5B: 896)
    d_llm: int = 896  # LLM hidden dim
    chunk_encoder: ChunkEncoderConfig = field(default_factory=ChunkEncoderConfig)
    resampler: ResamplerConfig = field(default_factory=ResamplerConfig)
    projection: ProjectionConfig = field(default_factory=ProjectionConfig)
    decoder_interface: DecoderInterfaceConfig = field(default_factory=DecoderInterfaceConfig)


@dataclass
class Phase1Config:
    """Phase 1: Memory pretraining (continuation + distillation)."""

    lr: float = 3e-4
    warmup_steps: int = 500
    max_steps: int = 50_000
    batch_size: int = 8
    grad_accum_steps: int = 4
    max_context_len: int = 4096
    alpha: float = 0.5  # Distillation loss weight
    freeze_llm: bool = True


@dataclass
class Phase2Config:
    """Phase 2: Task fine-tuning (answer + contrastive + diversity)."""

    lr: float = 1e-4
    warmup_steps: int = 200
    max_steps: int = 10_000
    batch_size: int = 4
    grad_accum_steps: int = 8
    max_context_len: int = 8192
    beta: float = 0.1  # Contrastive loss weight
    gamma: float = 0.01  # Diversity loss weight
    freeze_llm: bool = True


@dataclass
class Phase3Config:
    """Phase 3: Optional partial decoder unfreezing."""

    lr_encoder: float = 1e-5
    lr_decoder: float = 1e-5
    warmup_steps: int = 100
    max_steps: int = 5_000
    batch_size: int = 4
    grad_accum_steps: int = 8
    unfreeze_top_n_layers: int = 2


@dataclass
class TrainingConfig:
    """Training configuration."""

    phase: Literal[1, 2, 3] = 1
    phase1: Phase1Config = field(default_factory=Phase1Config)
    phase2: Phase2Config = field(default_factory=Phase2Config)
    phase3: Phase3Config = field(default_factory=Phase3Config)
    seed: int = 42
    fp16: bool = False
    bf16: bool = True
    max_grad_norm: float = 1.0
    weight_decay: float = 0.01
    log_every: int = 50
    eval_every: int = 500
    save_every: int = 1000
    output_dir: str = "outputs"
    wandb_project: str = "adamem"
    wandb_run: str | None = None


@dataclass
class DataConfig:
    """Data configuration."""

    # Phase 1
    pretrain_dataset: str = "HuggingFaceFW/fineweb"
    pretrain_subset: str = "sample-10BT"
    pretrain_local_path: str | None = None  # Local path to pre-downloaded parquet files
    pretrain_max_tokens: int = 2_000_000_000
    # Phase 2
    task_datasets: list[str] = field(
        default_factory=lambda: ["zai-org/LongBench", "hotpot_qa", "narrativeqa"]
    )
    # Common
    num_workers: int = 4
    max_context_len: int = 4096
    max_query_len: int = 512
    max_answer_len: int = 256


@dataclass
class AdaMemConfig:
    """Top-level configuration."""

    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    data: DataConfig = field(default_factory=DataConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> AdaMemConfig:
        with open(path) as f:
            raw = yaml.safe_load(f)
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, d: dict) -> AdaMemConfig:
        model_cfg = ModelConfig(
            **{k: v for k, v in d.get("model", {}).items()
               if k not in ("chunk_encoder", "resampler", "projection", "decoder_interface")},
            chunk_encoder=ChunkEncoderConfig(**d.get("model", {}).get("chunk_encoder", {})),
            resampler=ResamplerConfig(**d.get("model", {}).get("resampler", {})),
            projection=ProjectionConfig(**d.get("model", {}).get("projection", {})),
            decoder_interface=DecoderInterfaceConfig(
                **d.get("model", {}).get("decoder_interface", {})
            ),
        )
        training_cfg = TrainingConfig(
            **{k: v for k, v in d.get("training", {}).items()
               if k not in ("phase1", "phase2", "phase3")},
            phase1=Phase1Config(**d.get("training", {}).get("phase1", {})),
            phase2=Phase2Config(**d.get("training", {}).get("phase2", {})),
            phase3=Phase3Config(**d.get("training", {}).get("phase3", {})),
        )
        data_cfg = DataConfig(**d.get("data", {}))
        return cls(model=model_cfg, training=training_cfg, data=data_cfg)

    def to_yaml(self, path: str | Path) -> None:
        import dataclasses

        with open(path, "w") as f:
            yaml.dump(dataclasses.asdict(self), f, default_flow_style=False, sort_keys=False)
