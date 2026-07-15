"""Run configuration dataclasses shared across the characterization pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModelConfig:
    checkpoint: str = "LiquidAI/LFM2-350M"
    dtype: str = "bfloat16"
    device: str = "cuda"


@dataclass(frozen=True)
class AttentionStatsConfig:
    """Future-attention accumulation horizons, in query positions after the KV token."""

    horizons: tuple[int, ...] = (128, 512, 2048, 8192)
    top_k: int = 32


@dataclass(frozen=True)
class AblationConfig:
    tokens_per_example: int = 64
    retention_ratios: tuple[float, ...] = (1.0, 0.75, 0.5, 0.25, 0.125)


@dataclass(frozen=True)
class RunConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    attention_stats: AttentionStatsConfig = field(default_factory=AttentionStatsConfig)
    ablation: AblationConfig = field(default_factory=AblationConfig)
    max_context_tokens: int = 4096
    seed: int = 0
