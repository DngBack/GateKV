# GateKV

A characterization study: does LFM2's ShortConv (gated short convolution) signal predict which
attention KV-cache tokens are safe to evict?

## Background

LFM2 is a hybrid architecture that interleaves cheap ShortConv blocks (local mixing) with a small
number of GQA attention blocks (long-range retrieval) — e.g. 6 of 16 blocks in LFM2-350M/1.2B.
Attention KV-cache entries are the only explicit, randomly-addressable memory in this
architecture; ShortConv only propagates information locally through the residual stream. That
makes some KV tokens redundant (recoverable from local context) and some critical (the only place
certain information is addressable from).

This repo tests whether scalar features derived from the ShortConv gates (B, C) and their local
novelty/reconstructability have **incremental predictive value**, beyond attention mass alone,
for which KV tokens can be evicted without regret. It is a research characterization study, not a
production KV-cache compression system — see `docs`/the project plan for the full research
design (RQ1–RQ5) this is a first minimal slice of.

Built on HF `transformers` (`attn_implementation="eager"` + forward hooks), not vLLM: vLLM's
paged KV cache and fused attention kernels don't expose per-token attention probabilities or
support arbitrary per-token KV masking without custom kernel work. vLLM is the right tool for a
later, separate serving-throughput validation phase, once/if a policy is validated here.

## Setup

```bash
uv sync
```

Requires network access to the Hugging Face Hub (model + dataset downloads; both
`LiquidAI/LFM2-350M` / `LiquidAI/LFM2-1.2B` and `simonjegou/ruler` are ungated). Model weights
carry Liquid AI's "LFM Open License v1.0" — separate from this repo's Apache-2.0 code license.

## Project layout

```
src/gatekv/
  hooks.py            # forward-hook instrumentation: ShortConv B/C/x/conv_out + O(T) attention accumulators
  features.py          # ShortConv scalar features (novelty, local deviation, gate energy, past/self ratio)
  attention_stats.py    # windowed attention accumulators (sum/max/top-k-count per horizon)
  ablation.py           # per-layer KV masking (single-token and multi-token) + causal regret (KL/NLL)
  layer_sweep.py         # attention-score top-k retention baseline, swept across layers/ratios
  sampling.py            # attention x novelty quadrant sampling for the ablation budget
  predict.py             # sklearn predictor comparison (attention-only / ShortConv-only / combined)
  plots.py               # the 6 report figures
  data/
    ruler.py              # simonjegou/ruler, retokenized + filtered to a target token band
    synthetic.py           # repeated-needle / novel-irrelevant / smooth-important generators
scripts/
  m1_verify.py .. m4_verify.py   # per-milestone verification (shape/sanity/directionality checks)
  run_characterization.py         # end-to-end pipeline: features -> sampling -> ablation -> predictors -> figures
tests/                             # model-free unit tests for the pure math (features, attention stats, sampling)
```

## Running

Unit tests (fast, no model download):

```bash
uv run pytest tests/
```

Per-milestone verification against the real LFM2-350M model:

```bash
uv run python scripts/m1_verify.py   # instrumentation + feature shapes
uv run python scripts/m2_verify.py   # dataset generators
uv run python scripts/m3_verify.py   # causal ablation directionality (needle regret > filler regret)
uv run python scripts/m4_verify.py   # layer sensitivity sweep (no-op + monotonicity checks)
```

End-to-end characterization pipeline:

```bash
uv run python scripts/run_characterization.py \
  --checkpoint LiquidAI/LFM2-350M --out-dir results/m5 \
  --n-per-condition 2 --min-tokens 600 --max-tokens 900 --ablation-budget-per-layer 16
```

Writes a feature table (`feature_table.csv`) and 6 figures to `--out-dir`. The defaults above are
a small, fast *pipeline-validation* run — the full-scale study (300–500 examples, ~4K context,
~64 ablated tokens/layer/example; see the project plan) uses the same script with larger values,
and will take meaningfully longer (still cheap in absolute terms: both checkpoints are small
models, see the plan's compute-budget note).

To validate findings transfer to the 1.2B checkpoint (M6):

```bash
uv run python scripts/run_characterization.py \
  --checkpoint LiquidAI/LFM2-1.2B --out-dir results/m6 --n-per-condition 1
```

## Decision criterion

Not a new method — a quantitative conclusion: after controlling for attention mass, position, and
KV norm, does ShortConv-derived local-coverage have incremental predictive value for causal KV
eviction regret (`fig5`: does `combined` beat `attention_only` on held-out AUC, replicated across
checkpoints)? A positive result justifies the fuller GateKV research program; a negative result
still rules out "gate magnitude ≈ semantic salience" and points toward the fallback directions
noted in the project plan (local KV reconstructability, layer/KV-group budget allocation, key/value
geometry + ShortConv coverage).
