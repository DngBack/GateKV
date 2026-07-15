"""O(T)-memory windowed attention accumulators, reduced immediately from a full attention
matrix so the full [heads, T, T] tensor is never retained past one hook callback.
"""

from __future__ import annotations

import torch


def reduce_heads_to_kv_groups(attn_weights: torch.Tensor, num_key_value_groups: int) -> torch.Tensor:
    """attn_weights: (batch=1, num_attention_heads, T, T) -> (num_kv_heads, T, T), averaged
    over the query heads sharing each KV group (contiguous blocks, per repeat_kv's layout)."""
    batch, num_heads, t_q, t_k = attn_weights.shape
    if batch != 1:
        raise ValueError("this research harness processes one example at a time (batch=1)")
    num_kv_heads = num_heads // num_key_value_groups
    grouped = attn_weights[0].view(num_kv_heads, num_key_value_groups, t_q, t_k)
    return grouped.mean(dim=1)


def windowed_attention_stats(
    attn: torch.Tensor, horizons: tuple[int, ...], top_k: int
) -> dict[int, dict[str, torch.Tensor]]:
    """attn: (num_kv_heads, T, T), rows = query position i, cols = key/KV position j, causal
    (attn[i, j] == 0 for i < j). For each KV position j and horizon h, computes the attention
    *received from future queries* i in (j, j+h]:
      - sum: total attention mass received
      - max: largest single query's attention to j
      - topk_count: how many of those queries ranked j in their own top-`top_k` keys

    Self-attention (i == j) is excluded throughout, since it isn't "future demand" — this is
    enforced once (zeroing the diagonal) rather than subtracted per-horizon.
    """
    num_heads, seq_len, _ = attn.shape
    device = attn.device
    diag = torch.arange(seq_len, device=device)

    attn = attn.clone()
    attn[:, diag, diag] = 0.0

    cumsum = torch.cumsum(attn, dim=-2)  # cumsum[:, i, j] = sum_{i' <= i} attn[i', j]
    cummax = torch.cummax(attn, dim=-2).values

    k = min(top_k, seq_len)
    vals, idxs = attn.topk(k, dim=-1)
    hits = torch.zeros_like(attn)
    hits.scatter_(-1, idxs, (vals > 0).to(attn.dtype))
    hits_cumsum = torch.cumsum(hits, dim=-2)

    out: dict[int, dict[str, torch.Tensor]] = {}
    for h in horizons:
        end_idx = (diag + h).clamp(max=seq_len - 1)
        out[h] = {
            "sum": cumsum[:, end_idx, diag],
            "max": cummax[:, end_idx, diag],
            "topk_count": hits_cumsum[:, end_idx, diag],
        }
    return out
