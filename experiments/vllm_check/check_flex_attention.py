"""Feasibility check: does vLLM support (a) serving LFM2 at all, and (b) per-token KV masking
for a custom eviction policy, without writing a kernel from scratch?

Run with the isolated venv in this directory (see README.md here for setup):
    experiments/vllm_check/.venv/bin/python experiments/vllm_check/check_flex_attention.py
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_HOME", "./results/hf_cache")

CHECKPOINT = "LiquidAI/LFM2-350M"


def check_basic_generation() -> None:
    from vllm import LLM, SamplingParams

    llm = LLM(model=CHECKPOINT, gpu_memory_utilization=0.3, max_model_len=2048)
    out = llm.generate(["The capital of France is"], SamplingParams(max_tokens=10, temperature=0))
    text = out[0].outputs[0].text
    print(f"[FLASH_ATTN backend] generation: {text!r}")
    assert "Paris" in text


def check_flex_attention_backend() -> None:
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=CHECKPOINT,
        gpu_memory_utilization=0.3,
        max_model_len=2048,
        attention_backend="FLEX_ATTENTION",
    )
    out = llm.generate(["The capital of France is"], SamplingParams(max_tokens=10, temperature=0))
    text = out[0].outputs[0].text
    print(f"[FLEX_ATTENTION backend] generation: {text!r}")
    assert "Paris" in text


def inspect_custom_mask_mod_plugin_point() -> None:
    """Confirms (by reading source, not just trusting docs) that vLLM's FlexAttention backend
    looks for a `logical_mask_mod` attribute directly on the Attention layer module — a
    documented, non-hacky extension point for custom per-layer KV masking (e.g. an eviction
    policy), distinct from writing a whole new attention kernel.

    Caveats found in the same source:
    - This does NOT give access to post-softmax attention weights (FlexAttention is a fused
      kernel; the read side of the original characterization study still needs eager/HF).
    - Under full CUDA-graph capture, all layers must share the *same* mask_mod
      (`_maybe_get_custom_mask_mod` raises if they differ) — per-layer differing masks require
      disabling full-graph capture.
    """
    import inspect

    from vllm.v1.attention.backends import flex_attention as fa

    source = inspect.getsource(fa.FlexAttentionImpl.forward)
    assert 'getattr(layer, "logical_mask_mod", None)' in source, (
        "expected vLLM's FlexAttentionImpl.forward to read a per-layer logical_mask_mod "
        "attribute — source has changed since this was verified against vllm==0.25.1"
    )
    print("confirmed: FlexAttentionImpl.forward reads layer.logical_mask_mod each call")

    # _mask_mod_signature is native PyTorch FlexAttention API (torch.nn.attention.flex_attention),
    # not a vLLM invention — vLLM just adapts it for paged KV cache (physical->logical indices).
    from torch.nn.attention.flex_attention import _mask_mod_signature

    assert fa._mask_mod_signature is _mask_mod_signature
    print("mask_mod signature: (batch_idx, head_idx, q_idx, kv_idx) -> bool tensor (logical indices)")


if __name__ == "__main__":
    import sys

    # Each check gets its own process (invoke with --check=<name>) rather than running both
    # LLM() instantiations sequentially in one process: vLLM's engine subprocess doesn't
    # release GPU memory fast enough between them, and this GPU is shared with other tenants
    # already using most of its capacity — back-to-back instantiation OOMs.
    check = sys.argv[1] if len(sys.argv) > 1 else "all"
    if check in ("all", "basic"):
        check_basic_generation()
    if check in ("all", "flex"):
        check_flex_attention_backend()
    if check in ("all", "inspect"):
        inspect_custom_mask_mod_plugin_point()
    print("\nvLLM feasibility check PASSED")
