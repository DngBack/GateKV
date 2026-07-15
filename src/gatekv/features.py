"""Per-token scalar features derived from a Lfm2ShortConv layer's B, C, x, conv_out.

All functions take tensors of shape (..., seq, hidden) (batch dims optional leading axes)
and reduce over the trailing `hidden` axis, returning (..., seq) scalars per token.
"""

from __future__ import annotations

import torch


def input_innovation(U: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """||U_t - U_{t-1}|| / (||U_t|| + eps). First token gets 0 (no predecessor)."""
    diff = U[..., 1:, :] - U[..., :-1, :]
    num = diff.norm(dim=-1)
    denom = U[..., 1:, :].norm(dim=-1) + eps
    score = num / denom
    pad = torch.zeros_like(score[..., :1])
    return torch.cat([pad, score], dim=-1)


def multi_token_local_deviation(U: torch.Tensor, window: int, eps: float = 1e-6) -> torch.Tensor:
    """Deviation of U_t from the mean of the preceding `window` tokens (fewer near t=0)."""
    *batch_shape, seq, hidden = U.shape
    cumsum = torch.cumsum(U, dim=-2)
    zero = U.new_zeros(*batch_shape, 1, hidden)
    cumsum0 = torch.cat([zero, cumsum], dim=-2)  # cumsum0[..., i, :] = sum_{t < i} U_t
    idx = torch.arange(seq, device=U.device)
    lo = (idx - window).clamp(min=0)
    count = (idx - lo).clamp(min=1).to(U.dtype)
    window_sum = cumsum0[..., idx, :] - cumsum0[..., lo, :]
    local_mean = window_sum / count.view(*([1] * len(batch_shape)), seq, 1)
    diff = U - local_mean
    num = diff.norm(dim=-1)
    denom = U.norm(dim=-1) + eps
    return num / denom


def gate_energy(
    B: torch.Tensor, C: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns (RMS(B), RMS(C), mean(|B*C|)), each (..., seq)."""
    rms_b = B.pow(2).mean(dim=-1).sqrt()
    rms_c = C.pow(2).mean(dim=-1).sqrt()
    mean_abs_bc = (B * C).abs().mean(dim=-1)
    return rms_b, rms_c, mean_abs_bc


def past_self_contribution_ratio(
    Bx: torch.Tensor,
    conv_out: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """||V_past|| / (||V_self|| + ||V_past|| + eps).

    Exact decomposition of the causal depthwise conv output into a "self" contribution
    (current token, the last kernel tap) and a "past" contribution (older tokens), using
    conv_out - self_contribution = past_contribution rather than recomputing the conv.
    conv_weight: (hidden, 1, K) from Lfm2ShortConv.conv.weight (empirically verified: the
    *last* kernel tap multiplies the current-timestep input).
    """
    self_tap = conv_weight[:, 0, -1]  # (hidden,)
    v_self = Bx * self_tap
    if conv_bias is not None:
        v_self = v_self + conv_bias
    v_past = conv_out - v_self
    self_norm = v_self.norm(dim=-1)
    past_norm = v_past.norm(dim=-1)
    return past_norm / (self_norm + past_norm + eps)
