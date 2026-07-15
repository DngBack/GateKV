"""Forward-hook instrumentation for LFM2: captures raw ShortConv activations (B, C, x, conv_out)
and reduces attention weights to O(T) accumulators, without modifying transformers source.

Grounded in transformers' Lfm2ShortConv / Lfm2Attention / Lfm2DecoderLayer source:
- Lfm2ShortConv.forward dispatches to a CUDA fast path (causal_conv1d_fn) whenever available on
  CUDA tensors, which never calls the `conv` submodule directly — a hook on it would silently
  never fire. `force_shortconv_slow_path` rebinds `forward` to always use `slow_forward`.
- Inside `slow_forward`, `in_proj` and `conv` are called positionally, so plain forward hooks see
  their inputs/outputs. `self_attn` is always called with keyword arguments inside
  `Lfm2DecoderLayer.forward`, but we only need its *output* (attn_output, attn_weights), which a
  plain forward hook also sees regardless of the caller's argument style.
- `Lfm2Attention.forward` always computes and returns attn_weights (not gated behind
  `output_attentions`), so we never pass `output_attentions=True` at the top-level model call —
  that would make HF's own output-capturing retain all attention layers' full [B,H,T,T] matrices
  at once. Reducing to O(T) accumulators inside the hook, under torch.inference_mode(), keeps
  memory bounded.
"""

from __future__ import annotations

import types
from dataclasses import dataclass, field

import torch
from torch import nn
from torch.utils.hooks import RemovableHandle
from transformers.models.lfm2.modeling_lfm2 import Lfm2Attention, Lfm2ShortConv

from gatekv.attention_stats import reduce_heads_to_kv_groups, windowed_attention_stats


def _always_slow_forward(
    self: Lfm2ShortConv,
    hidden_states: torch.Tensor,
    past_key_values=None,
    attention_mask: torch.Tensor | None = None,
    seq_idx: torch.IntTensor | None = None,
):
    # Lfm2DecoderLayer always calls `self.conv(hidden_states=..., ...)` by keyword, matching
    # the original `forward`'s signature (not `slow_forward`'s, whose first arg is named `x`) —
    # keep that keyword-compatible signature here and delegate positionally.
    return self.slow_forward(hidden_states, past_key_values, attention_mask, seq_idx=seq_idx)


def force_shortconv_slow_path(model: nn.Module) -> int:
    """Rebind every Lfm2ShortConv instance's forward to always call slow_forward, so
    in_proj/conv hooks fire deterministically regardless of whether the optional
    causal-conv1d CUDA package is installed. Returns the number of instances patched."""
    n = 0
    for module in model.modules():
        if isinstance(module, Lfm2ShortConv):
            module.forward = types.MethodType(_always_slow_forward, module)
            n += 1
    return n


@dataclass
class ConvLayerCapture:
    layer_idx: int
    conv_weight: torch.Tensor  # (hidden, 1, K), static
    conv_bias: torch.Tensor | None  # (hidden,), static
    B: torch.Tensor | None = None  # (batch, seq, hidden)
    C: torch.Tensor | None = None
    x: torch.Tensor | None = None
    Bx: torch.Tensor | None = None
    conv_out: torch.Tensor | None = None


@dataclass
class AttentionLayerCapture:
    layer_idx: int
    num_key_value_groups: int
    stats: dict[int, dict[str, torch.Tensor]] = field(default_factory=dict)


class Instrumentation:
    """Attaches forward hooks to every ShortConv and attention layer of an LFM2 model.

    Usage:
        with Instrumentation(model, horizons=(128, 512)) as instr:
            with torch.inference_mode():
                model(input_ids=ids)
        # instr.conv_captures[layer_idx], instr.attn_captures[layer_idx]
    """

    def __init__(self, model: nn.Module, horizons: tuple[int, ...] = (128, 512, 2048, 8192), top_k: int = 32):
        self.model = model
        self.horizons = horizons
        self.top_k = top_k
        self.conv_captures: dict[int, ConvLayerCapture] = {}
        self.attn_captures: dict[int, AttentionLayerCapture] = {}
        self.num_conv_layers_patched = 0
        self._handles: list[RemovableHandle] = []

    def attach(self) -> None:
        self.num_conv_layers_patched = force_shortconv_slow_path(self.model)
        for layer_idx, layer in enumerate(self.model.model.layers):
            if layer.is_attention_layer:
                self._attach_attention(layer_idx, layer.self_attn)
            else:
                self._attach_conv(layer_idx, layer.conv)

    def detach(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def reset(self) -> None:
        self.conv_captures.clear()
        self.attn_captures.clear()

    def __enter__(self) -> "Instrumentation":
        self.attach()
        return self

    def __exit__(self, *exc_info) -> None:
        self.detach()

    def _attach_conv(self, layer_idx: int, conv_module: Lfm2ShortConv) -> None:
        capture = ConvLayerCapture(
            layer_idx=layer_idx,
            conv_weight=conv_module.conv.weight.detach(),
            conv_bias=conv_module.conv.bias.detach() if conv_module.conv.bias is not None else None,
        )
        self.conv_captures[layer_idx] = capture

        def in_proj_hook(module: nn.Module, args: tuple, output: torch.Tensor) -> None:
            # output: (batch, seq, 3*hidden), pre-transpose -> chunk on the last axis.
            B, C, x = output.chunk(3, dim=-1)
            capture.B, capture.C, capture.x = B.detach(), C.detach(), x.detach()
            capture.Bx = (B * x).detach()

        def conv_hook(module: nn.Module, args: tuple, output: torch.Tensor) -> None:
            # output (pre-slice): (batch, hidden, seq + K - 1); slice to seqlen then transpose
            # to the uniform (batch, seq, hidden) layout used everywhere else in this module.
            seqlen = capture.x.shape[1]
            capture.conv_out = output[..., :seqlen].transpose(-1, -2).detach()

        self._handles.append(conv_module.in_proj.register_forward_hook(in_proj_hook))
        self._handles.append(conv_module.conv.register_forward_hook(conv_hook))

    def _attach_attention(self, layer_idx: int, attn_module: Lfm2Attention) -> None:
        capture = AttentionLayerCapture(
            layer_idx=layer_idx, num_key_value_groups=attn_module.num_key_value_groups
        )
        self.attn_captures[layer_idx] = capture

        def attn_hook(module: Lfm2Attention, args: tuple, output: tuple) -> None:
            _, attn_weights = output
            grouped = reduce_heads_to_kv_groups(attn_weights, module.num_key_value_groups)
            capture.stats = windowed_attention_stats(grouped, self.horizons, self.top_k)

        self._handles.append(attn_module.register_forward_hook(attn_hook))
