"""Per-layer, per-token KV eviction ablation and causal regret measurement.

The `attention_mask` kwarg is the *same tensor object* across every attention layer's call
(confirmed empirically against `Lfm2Model.forward` — it builds `causal_mask_mapping` once, keyed
by layer type, not layer index). So masking one KV token at one specific attention layer only
requires a `register_forward_pre_hook(..., with_kwargs=True)` scoped to that one `Lfm2Attention`
instance, cloning the mask before modifying it — never mutating the shared tensor other layers
still read. The token stays in the sequence (no RoPE position shift), only its attention
contribution at that one layer is removed for queries after it.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import nn


@contextmanager
def mask_kv_token_at_layer(model: nn.Module, layer_idx: int, kv_position: int):
    """While active, the attention layer at `layer_idx` cannot attend to `kv_position` from any
    query position after it. All other layers, and all other query/key positions, are
    unaffected."""
    layer = model.model.layers[layer_idx]
    if not layer.is_attention_layer:
        raise ValueError(f"layer {layer_idx} is not an attention layer")

    def pre_hook(module: nn.Module, args: tuple, kwargs: dict):
        mask = kwargs["attention_mask"].clone()
        mask[:, :, kv_position + 1 :, kv_position] = torch.finfo(mask.dtype).min
        kwargs["attention_mask"] = mask
        return args, kwargs

    handle = layer.self_attn.register_forward_pre_hook(pre_hook, with_kwargs=True)
    try:
        yield
    finally:
        handle.remove()


@contextmanager
def mask_many_kv_tokens_at_layer(model: nn.Module, layer_idx: int, kv_positions: list[int]):
    """Batched generalization of `mask_kv_token_at_layer`: while active, a forward pass with
    batch size len(kv_positions) has batch item b's KV position kv_positions[b] masked (from
    queries after it) — a *different* single-token ablation per batch item, computed in one
    forward pass instead of one pass per position."""
    layer = model.model.layers[layer_idx]
    if not layer.is_attention_layer:
        raise ValueError(f"layer {layer_idx} is not an attention layer")

    def pre_hook(module: nn.Module, args: tuple, kwargs: dict):
        base_mask = kwargs["attention_mask"]
        seq_len = base_mask.shape[-1]
        n = len(kv_positions)
        device = base_mask.device
        mask = base_mask.expand(n, *base_mask.shape[1:]).clone()

        b_idx = torch.arange(n, device=device).view(n, 1).expand(n, seq_len)
        row_idx = torch.arange(seq_len, device=device).view(1, seq_len).expand(n, seq_len)
        col_idx = torch.tensor(kv_positions, device=device).view(n, 1).expand(n, seq_len)
        future = row_idx > col_idx

        current = mask[b_idx, 0, row_idx, col_idx]
        min_val = torch.finfo(mask.dtype).min
        mask[b_idx, 0, row_idx, col_idx] = torch.where(future, torch.full_like(current, min_val), current)

        kwargs["attention_mask"] = mask
        return args, kwargs

    handle = layer.self_attn.register_forward_pre_hook(pre_hook, with_kwargs=True)
    try:
        yield
    finally:
        handle.remove()


@contextmanager
def mask_evicted_positions_batch_at_layer(model: nn.Module, layer_idx: int, keep_masks: torch.Tensor):
    """Generalizes `mask_kv_token_at_layer` to many positions and many independent retention
    policies at once: while active, a forward pass with batch size keep_masks.shape[0] has batch
    item b's evicted set (~keep_masks[b]) masked from queries after each evicted position — a
    *different* retention policy per batch item (e.g. one per retention ratio), in one forward
    pass instead of one pass per policy. keep_masks: (batch, seq_len) bool (a single policy is
    just batch size 1)."""
    layer = model.model.layers[layer_idx]
    if not layer.is_attention_layer:
        raise ValueError(f"layer {layer_idx} is not an attention layer")

    def pre_hook(module: nn.Module, args: tuple, kwargs: dict):
        base_mask = kwargs["attention_mask"]
        n, seq_len = keep_masks.shape
        device = base_mask.device
        mask = base_mask.expand(n, *base_mask.shape[1:]).clone()

        row_idx = torch.arange(seq_len, device=device).view(1, seq_len, 1)
        col_idx = torch.arange(seq_len, device=device).view(1, 1, seq_len)
        future = row_idx > col_idx  # (1, seq_len, seq_len)
        evict = (~keep_masks.to(device)).view(n, 1, seq_len)  # (n, 1, seq_len)
        should_mask = future & evict  # (n, seq_len, seq_len)

        min_val = torch.finfo(mask.dtype).min
        mask[:, 0] = torch.where(should_mask, torch.full_like(mask[:, 0], min_val), mask[:, 0])

        kwargs["attention_mask"] = mask
        return args, kwargs

    handle = layer.self_attn.register_forward_pre_hook(pre_hook, with_kwargs=True)
    try:
        yield
    finally:
        handle.remove()


@dataclass
class RegretResult:
    layer_idx: int
    kv_position: int
    kl: float
    nll_delta: float


def kl_and_nll_delta(
    input_ids: torch.Tensor,
    baseline_logits: torch.Tensor,
    masked_logits: torch.Tensor,
    q_start: int,
    q_end: int,
) -> tuple[float, float]:
    """KL(base || masked) and ΔNLL, averaged over logit positions [q_start, q_end] (inclusive;
    each predicts the token immediately after it). Shared by single-token and multi-token
    (layer-sweep) regret measurement."""
    base = baseline_logits[:, q_start : q_end + 1, :].float()
    masked = masked_logits[:, q_start : q_end + 1, :].float()

    base_logp = torch.log_softmax(base, dim=-1)
    masked_logp = torch.log_softmax(masked, dim=-1)
    kl = torch.sum(base_logp.exp() * (base_logp - masked_logp), dim=-1).mean().item()

    targets = input_ids[:, q_start + 1 : q_end + 2]
    base_nll = -base_logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1).mean().item()
    masked_nll = -masked_logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1).mean().item()
    return kl, masked_nll - base_nll


@torch.inference_mode()
def measure_causal_regret(
    model: nn.Module,
    input_ids: torch.Tensor,
    layer_idx: int,
    kv_position: int,
    baseline_logits: torch.Tensor,
    query_start: int | None = None,
    query_end: int | None = None,
) -> RegretResult:
    """baseline_logits: (1, seq_len, vocab) full-KV logits from an unmasked forward pass on the
    same input_ids — computed once by the caller and reused across many ablations, since it
    doesn't change per (layer, kv_position).

    Regret is measured over logit positions [query_start, query_end] (inclusive; each predicts
    the token immediately after it), clamped to start no earlier than kv_position + 1 (positions
    at or before it can't attend to it anyway, under the causal mask, so masking there is a
    no-op). Defaults to every position through the end of the sequence, but pass a tighter
    window (e.g. an answer span) when only a specific downstream span matters — averaging over
    the full remaining sequence dilutes the signal with unrelated continuation.
    """
    seq_len = input_ids.shape[1]
    q_start = kv_position + 1 if query_start is None else max(query_start, kv_position + 1)
    q_end = seq_len - 2 if query_end is None else min(query_end, seq_len - 2)
    if q_start > q_end:
        return RegretResult(layer_idx=layer_idx, kv_position=kv_position, kl=0.0, nll_delta=0.0)

    with mask_kv_token_at_layer(model, layer_idx, kv_position):
        masked_logits = model(input_ids=input_ids).logits

    kl, nll_delta = kl_and_nll_delta(input_ids, baseline_logits, masked_logits, q_start, q_end)
    return RegretResult(layer_idx=layer_idx, kv_position=kv_position, kl=kl, nll_delta=nll_delta)


@torch.inference_mode()
def measure_causal_regret_batch(
    model: nn.Module,
    input_ids: torch.Tensor,
    layer_idx: int,
    kv_positions: list[int],
    baseline_logits: torch.Tensor,
    query_end: int | None = None,
    max_batch_size: int = 16,
) -> list[RegretResult]:
    """Batched version of `measure_causal_regret`: ablates every position in `kv_positions` at
    the same layer, `max_batch_size` at a time, instead of one forward pass per position — the
    main cost of the ablation stage, so this is where batching matters most. Each position's
    regret window still starts at its own kv_position + 1 (can't share one window across
    different kv_positions) through a shared `query_end` (defaults to the end of the sequence).

    `max_batch_size` bounds peak memory: attention-weight tensors scale with
    batch_size * seq_len^2, so it's capped rather than batching everything in one shot.
    """
    seq_len = input_ids.shape[1]
    q_end = seq_len - 2 if query_end is None else min(query_end, seq_len - 2)

    results: list[RegretResult] = []
    for chunk_start in range(0, len(kv_positions), max_batch_size):
        chunk = kv_positions[chunk_start : chunk_start + max_batch_size]
        n = len(chunk)
        batched_ids = input_ids.expand(n, -1)

        with mask_many_kv_tokens_at_layer(model, layer_idx, chunk):
            masked_logits = model(input_ids=batched_ids).logits  # (n, seq_len, vocab)

        for i, kv_position in enumerate(chunk):
            q_start = kv_position + 1
            if q_start > q_end:
                results.append(RegretResult(layer_idx=layer_idx, kv_position=kv_position, kl=0.0, nll_delta=0.0))
                continue
            kl, nll_delta = kl_and_nll_delta(
                input_ids, baseline_logits, masked_logits[i : i + 1], q_start, q_end
            )
            results.append(RegretResult(layer_idx=layer_idx, kv_position=kv_position, kl=kl, nll_delta=nll_delta))
    return results
