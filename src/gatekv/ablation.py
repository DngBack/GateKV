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
def mask_evicted_positions_at_layer(model: nn.Module, layer_idx: int, keep_mask: torch.Tensor):
    """Generalizes `mask_kv_token_at_layer` to many positions at once: while active, the
    attention layer at `layer_idx` cannot attend to any position where `keep_mask` (shape
    (seq_len,), bool) is False, from any query position after it. Vectorized (no per-position
    hook/forward pass) so it's cheap enough for a retention-ratio sweep."""
    layer = model.model.layers[layer_idx]
    if not layer.is_attention_layer:
        raise ValueError(f"layer {layer_idx} is not an attention layer")

    seq_len = keep_mask.shape[0]
    evicted_positions = (~keep_mask).nonzero(as_tuple=True)[0]

    def pre_hook(module: nn.Module, args: tuple, kwargs: dict):
        mask = kwargs["attention_mask"].clone()
        device = mask.device
        if evicted_positions.numel() > 0:
            evicted = evicted_positions.to(device)
            q_idx = torch.arange(seq_len, device=device).view(1, 1, seq_len, 1)
            j_idx = evicted.view(1, 1, 1, -1)
            future = q_idx > j_idx  # (1, 1, seq_len, num_evicted): mask only queries after each
            min_val = torch.finfo(mask.dtype).min
            col = mask[:, :, :, evicted]
            mask[:, :, :, evicted] = torch.where(future, torch.full_like(col, min_val), col)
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
