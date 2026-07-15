"""Attention x novelty quadrant sampling: picks a token-position budget balanced across
(high/low attention-received) x (high/low novelty), so the causal-ablation budget covers all
four regimes rather than being dominated by whichever is most common.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import torch


@dataclass
class QuadrantSample:
    kv_position: int
    quadrant: str
    attention_score: float
    novelty_score: float


def assign_quadrants(attention_score: torch.Tensor, novelty_score: torch.Tensor) -> list[str]:
    """Splits each score at its own median; returns one of the 4 quadrant labels per token.

    Uses `torch.quantile(..., 0.5)` (the conventional, interpolated median) rather than
    `torch.Tensor.median()`, which returns the *lower* of the two middle values for even-length
    inputs — with duplicate/tied scores that can push every element onto the "high" side.
    """
    # .item() *before* the loop: comparing a Python float against a still-on-device 0-dim CUDA
    # tensor inside a per-token loop forces a host-device sync on every comparison — this alone
    # was the dominant cost of the whole sampling stage (seconds, vs. microseconds once fixed).
    attn_median = torch.quantile(attention_score.float(), 0.5).item()
    novelty_median = torch.quantile(novelty_score.float(), 0.5).item()
    labels = []
    for a, n in zip(attention_score.tolist(), novelty_score.tolist()):
        a_label = "high_attn" if a >= attn_median else "low_attn"
        n_label = "high_novelty" if n >= novelty_median else "low_novelty"
        labels.append(f"{a_label}_{n_label}")
    return labels


def sample_tokens_across_quadrants(
    attention_score: torch.Tensor,
    novelty_score: torch.Tensor,
    budget: int,
    seed: int = 0,
    min_kv_position: int = 0,
    max_kv_position: int | None = None,
) -> list[QuadrantSample]:
    """attention_score, novelty_score: (seq_len,) per-token scores. Positions are restricted to
    [min_kv_position, max_kv_position) (e.g. to exclude the tail with too little future context
    to measure regret over), bucketed into the 4 quadrants, and sampled ~budget//4 per quadrant."""
    rng = random.Random(seed)
    seq_len = attention_score.shape[-1]
    if max_kv_position is None:
        max_kv_position = seq_len

    positions = list(range(min_kv_position, max_kv_position))
    a_slice = attention_score[min_kv_position:max_kv_position]
    n_slice = novelty_score[min_kv_position:max_kv_position]
    labels = assign_quadrants(a_slice, n_slice)

    buckets: dict[str, list[int]] = {}
    for pos, label in zip(positions, labels):
        buckets.setdefault(label, []).append(pos)

    per_quadrant = max(1, budget // 4)
    samples: list[QuadrantSample] = []
    for label, bucket_positions in buckets.items():
        rng.shuffle(bucket_positions)
        for pos in bucket_positions[:per_quadrant]:
            idx = pos - min_kv_position
            samples.append(
                QuadrantSample(
                    kv_position=pos,
                    quadrant=label,
                    attention_score=a_slice[idx].item(),
                    novelty_score=n_slice[idx].item(),
                )
            )
    return samples
