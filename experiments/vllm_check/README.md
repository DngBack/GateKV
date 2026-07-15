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

## Phase-2 prototype: does it actually run faster? (build_eviction_demo*.py, run_eviction_demo.py)

Built the static-decision prototype described above: `build_eviction_demo.py` (main gatekv venv)
scores a prompt's tokens with the HF-based `layer_sweep.compute_retention_scores`, aggregates to
block-level importance (block size 16, matching vLLM's paged-KV-cache page size — required so a
fully-evicted *block* can actually be skipped, not just individual masked tokens within a
still-loaded block), and picks the top blocks per attention layer to keep at a target retention
ratio informed directly by this project's own layer-sensitivity heatmap
(`results/full_run/fig1_layer_heatmap.png`: layer 2 keeps 90%, layer 5 keeps 50%, layers 8/10/12/14
keep 15% each). `run_eviction_demo.py` (vLLM venv) loads that decision and, in `evicted` mode,
attaches it via `layer.logical_mask_mod` + a `BlockSparsityHint` (the mechanism FlexAttention
needs to actually prune fully-masked blocks *before* the kernel runs — without it,
`logical_mask_mod` alone is correctness-only and is *slower* than no mask at all, since
FlexAttention still iterates every KV block).

Four runs, escalating in scale and rigor, all against `LiquidAI/LFM2-350M`:

| Test | Context | Retention | Speed vs. baseline | Answer correct? |
|---|---|---|---|---|
| Uniform, no hint | 2,665 tok | 50% (all layers) | 51% slower | ✅ |
| Uniform + BlockSparsityHint | 2,665 tok | 50% (all layers) | 36% slower | ✅ |
| Uniform + hint, aggressive | 3,811 tok | 20% (all layers) | **5.5% faster** | ❌ (degenerated to repetition) |
| Per-layer (protects layer 2), eager | 3,811 tok | 33% avg, per-layer | 44% slower | ❌ |
| Per-layer (protects layer 2), eager | 13,137 tok (real trace, see below) | 33% avg, per-layer | 21% slower | (no ground truth — outputs differ but both stay coherent) |

**A real bug was found and fixed mid-series**: the accuracy check was
`any(a in text for a in expected_answer)`, which iterates over individual *characters* of the
answer string (e.g. `"87425"`) rather than checking the whole substring — it silently
false-positived whenever any single digit of the answer appeared anywhere else in the generated
text (e.g. matching the `"2"` in `"ACCOUNT-902"`). Fixed to `expected_answer in text`. This is
exactly the kind of check-your-own-instrumentation bug worth calling out: always eyeball the
actual generated text, don't trust a boolean summary alone.

**Honest conclusions:**
- **The correctness mechanism is real** — verified against actual free-running generation (not
  just an isolated forward pass), preserves the model's ability to answer correctly at moderate
  retention (50% uniform), and degrades in the *predicted direction* at aggressive retention
  (matching the characterization study's own layer-sensitivity finding, though the specific "safe"
  per-layer ratios measured on one dataset didn't transfer cleanly to a fresh example).
- **No net speedup was observed in any of the 5 runs**, including at 13K tokens (5x longer than
  the first test) — this rules out "just needs more context" as the explanation. The most likely
  cause: per-layer differing masks require `enforce_eager=True` (full-CUDA-graph capture requires
  every layer to share one `logical_mask_mod`), and that cost dominates whatever KV-compute is
  saved, at least at 350M scale. The one run that *did* show a (small, accuracy-sacrificing)
  speedup was the uniform-mask case, which could still use CUDA graphs.
- **Next things to try, in rough order of promise**: (a) check whether vLLM's `PIECEWISE`
  cudagraph mode (rather than `enforce_eager=True` fully disabling graphs) tolerates per-layer
  masks — would keep some graph-capture speedup while allowing differentiated layers; (b) profile
  with `torch.profiler` to confirm whether BlockSparsityHint is actually pruning compute or just
  adding Python-level overhead; (c) retest at a larger model size (1.2B+), where attention's share
  of total compute is proportionally larger and KV-eviction savings would have to show up more.

### Trace-replay test (build_eviction_demo_trace.py)

To rule out "the synthetic single-needle prompt is too short" as the reason for no speedup,
re-ran the same per-layer eviction against a real serving-benchmark replay trace
(`experiments/data/trace-round1.jsonl` — 120 synthetic-content conversations, ~79K-167K chars
each, captured for a different model/benchmark; reused here only for its realistic length/shape,
via `build_eviction_demo_trace.py`, one of its shorter records at ~13.1K tokens). This trace has
no ground-truth answer (it's a throughput/latency load-test trace, not a retrieval task), so only
speed and qualitative output coherence were compared — see the table above. Same result: still
slower, not faster.
