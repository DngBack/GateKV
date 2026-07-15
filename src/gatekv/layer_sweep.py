"""Layer sensitivity sweep: an attention-score top-k retention baseline (H2O/SnapKV-style),
applied to exactly one attention layer at a time (all other layers keep full KV), across a range
of retention ratios — to see whether GQA layers differ in how much KV compression they tolerate.

Retention scoring is a simple, single-forward-pass oracle: total attention received from every
future query position at that layer (reusing `attention_stats.windowed_attention_stats` with a
horizon covering the whole sequence), averaged over the layer's KV heads. This is a common
baseline for measuring *sensitivity*, not a deployable streaming policy — M5 is where a
ShortConv-informed predictor gets compared against it properly.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from gatekv.ablation import kl_and_nll_delta, mask_evicted_positions_batch_at_layer
from gatekv.hooks import Instrumentation


def compute_retention_scores(model: nn.Module, input_ids: torch.Tensor, layer_idx: int) -> torch.Tensor:
    """Returns a (seq_len,) score per KV position at `layer_idx`: total attention received from
    every future query position, averaged over KV heads. Higher = more important to keep."""
    seq_len = input_ids.shape[1]
    instr = Instrumentation(model, horizons=(seq_len,), top_k=1)
    with instr:
        with torch.inference_mode():
            model(input_ids=input_ids)
    stats = instr.attn_captures[layer_idx].stats[seq_len]["sum"]  # (num_kv_heads, seq_len)
    return stats.mean(dim=0)


@dataclass
class LayerSweepResult:
    layer_idx: int
    ratio: float
    num_kept: int
    kl: float
    nll_delta: float


@torch.inference_mode()
def sweep_layer_sensitivity(
    model: nn.Module,
    input_ids: torch.Tensor,
    baseline_logits: torch.Tensor,
    layer_idx: int,
    ratios: tuple[float, ...],
    query_start: int | None = None,
    query_end: int | None = None,
    retention_scores: torch.Tensor | None = None,
    max_batch_size: int = 16,
) -> list[LayerSweepResult]:
    """For each ratio, keeps only the top `ratio * seq_len` KV positions at `layer_idx` (by
    `retention_scores` — pass in an already-computed score, e.g. from the same instrumented
    forward pass used to build features elsewhere, to avoid recomputing it here via
    `compute_retention_scores`) and measures KL/NLL regret over [query_start, query_end] against
    `baseline_logits`. ratio=1.0 keeps everything (a no-op).

    All ratios (up to `max_batch_size` at a time) are evaluated in a single batched forward pass
    rather than one pass per ratio, since they share the same input_ids and only differ in which
    positions get evicted.
    """
    seq_len = input_ids.shape[1]
    q_start = 0 if query_start is None else query_start
    q_end = seq_len - 2 if query_end is None else min(query_end, seq_len - 2)

    if retention_scores is None:
        retention_scores = compute_retention_scores(model, input_ids, layer_idx)
    order = torch.argsort(retention_scores, descending=True)

    keep_counts = [max(1, min(seq_len, int(round(ratio * seq_len)))) for ratio in ratios]
    keep_masks = torch.zeros(len(ratios), seq_len, dtype=torch.bool, device=retention_scores.device)
    for b, keep_count in enumerate(keep_counts):
        keep_masks[b, order[:keep_count]] = True

    results: list[LayerSweepResult] = []
    for chunk_start in range(0, len(ratios), max_batch_size):
        chunk_ratios = ratios[chunk_start : chunk_start + max_batch_size]
        chunk_keep_counts = keep_counts[chunk_start : chunk_start + max_batch_size]
        chunk_masks = keep_masks[chunk_start : chunk_start + max_batch_size]

        with mask_evicted_positions_batch_at_layer(model, layer_idx, chunk_masks):
            masked_logits = model(input_ids=input_ids.expand(len(chunk_ratios), -1)).logits

        for i, (ratio, keep_count) in enumerate(zip(chunk_ratios, chunk_keep_counts)):
            kl, nll_delta = kl_and_nll_delta(input_ids, baseline_logits, masked_logits[i : i + 1], q_start, q_end)
            results.append(
                LayerSweepResult(layer_idx=layer_idx, ratio=ratio, num_kept=keep_count, kl=kl, nll_delta=nll_delta)
            )
    return results
