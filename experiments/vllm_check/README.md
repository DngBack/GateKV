# vLLM feasibility check

A standalone check of whether vLLM can serve LFM2, and whether its FlexAttention backend exposes
a usable extension point for custom per-token KV masking (the "write side" of an eviction
policy) — run separately from the main characterization pipeline (`../../src/gatekv`), which
stays on HF `transformers` per the project's foundation decision (see
`../../docs/STATUS_AND_ROADMAP.md`).

vLLM pins its own torch/CUDA/Python versions, so this lives in its **own venv**, isolated from
the main `gatekv` research venv, to avoid destabilizing it.

## Setup

```bash
# conda's Python (has dev headers — needed for Triton/flashinfer JIT kernel compilation;
# the system python3.12 here lacks python3.12-dev, which breaks vLLM's first-run JIT compiles)
uv venv experiments/vllm_check/.venv --python /opt/conda/bin/python3.13
uv pip install --python experiments/vllm_check/.venv/bin/python vllm ninja
```

## Running

```bash
export PATH="$(pwd)/experiments/vllm_check/.venv/bin:$PATH"   # put ninja on PATH
export CUDA_VISIBLE_DEVICES=1   # pick a GPU with room; this machine's GPUs are shared

experiments/vllm_check/.venv/bin/python experiments/vllm_check/check_flex_attention.py basic
experiments/vllm_check/.venv/bin/python experiments/vllm_check/check_flex_attention.py flex
experiments/vllm_check/.venv/bin/python experiments/vllm_check/check_flex_attention.py inspect
```

Run each check as a **separate process** (as above), not sequentially in one script — vLLM's
engine subprocess doesn't release GPU memory fast enough between successive `LLM()`
instantiations in the same process, which OOMs on a GPU already shared with other tenants.

## Findings (verified against `vllm==0.25.1`, `transformers==5.13.1`)

1. **LFM2 loads and generates correctly in vLLM**, on both the default (`FLASH_ATTN`) and
   `FLEX_ATTENTION` attention backends.
2. **vLLM's FlexAttention backend has a real, documented per-layer masking extension point**:
   `FlexAttentionImpl.forward()` reads a `logical_mask_mod` attribute directly off the `Attention`
   layer module every call (`vllm/v1/attention/backends/flex_attention.py`), and rebuilds the
   block mask if it changed. Setting `some_layer.logical_mask_mod = my_mask_fn` (a standard
   PyTorch FlexAttention `_mask_mod_signature`: `(batch, head, q_idx, kv_idx) -> bool`, using
   *logical* sequence indices — vLLM handles the physical paged-KV-cache translation internally)
   is enough to implement a custom per-token KV eviction policy **without writing a new attention
   kernel**. This is a meaningfully more optimistic finding than the earlier research (which
   assumed "custom FlexAttention mask_mod = high effort, no prior art" and steered the
   characterization study onto HF transformers instead — that foundation decision was still
   right for the *characterization* phase, but this changes the picture for a *later* serving
   integration).
3. **This does not solve the "read" side.** FlexAttention is a fused kernel — it never
   materializes or returns post-softmax attention weights, so it can't be used to compute the
   attention-received scores the characterization study needs. That still requires HF eager mode
   (or a precomputed, offline decision — see below).
4. **Caveat:** under full CUDA-graph capture, every layer must share the *same* `logical_mask_mod`
   (`_maybe_get_custom_mask_mod` raises if they differ) — per-layer differentiated eviction
   requires disabling full-graph capture, at some decode-throughput cost.

## What this changes for the roadmap

Not "redo the characterization study in vLLM" — the read-side limitation still stands, and the
characterization study's own findings aren't statistically validated yet (see
`../../docs/STATUS_AND_ROADMAP.md` §4-5). But it does make a concrete **static-decision serving
prototype** tractable as a later step: use the existing HF-based scoring pipeline
(`src/gatekv/layer_sweep.py`, `src/gatekv/predict.py`) to decide, offline, which KV positions to
keep for a given prompt, then serve that same prompt through vLLM with `logical_mask_mod`
enforcing the decision — measuring real throughput/memory numbers without needing vLLM to do any
scoring itself. That's a reasonable "phase 2" experiment once the characterization study's
findings are validated at full scale, not a replacement for the validation itself.
