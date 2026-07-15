"""Correctness check for the batched ablation/sweep functions: batched results must match the
original sequential (one-forward-pass-per-item) results, since batching should only change
*how* the same computation is scheduled, not *what* it computes.
"""

from __future__ import annotations

import os
import random

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from gatekv.ablation import measure_causal_regret, measure_causal_regret_batch
from gatekv.data.synthetic import build_eval_text, generate_repeated_needle
from gatekv.layer_sweep import compute_retention_scores, sweep_layer_sensitivity

os.environ.setdefault("HF_HOME", "./results/hf_cache")

CHECKPOINT = "LiquidAI/LFM2-350M"


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT)
    model = AutoModelForCausalLM.from_pretrained(CHECKPOINT, attn_implementation="eager", dtype=torch.bfloat16).to(device)
    model.eval()

    rng = random.Random(0)
    ex = generate_repeated_needle(rng, "batch-check", min_chars=1200, num_repeats=2)
    eval_text, _, _ = build_eval_text(ex)
    input_ids = tokenizer(eval_text, return_tensors="pt").input_ids.to(device)
    seq_len = input_ids.shape[1]
    print(f"seq_len={seq_len}")

    with torch.inference_mode():
        baseline_logits = model(input_ids=input_ids).logits

    layer_idx = [i for i, t in enumerate(model.config.layer_types) if t == "full_attention"][2]
    kv_positions = list(range(5, seq_len - 10, max(1, (seq_len - 15) // 12)))[:12]
    print(f"layer_idx={layer_idx}, testing {len(kv_positions)} kv_positions")

    sequential = [measure_causal_regret(model, input_ids, layer_idx, p, baseline_logits) for p in kv_positions]
    batched = measure_causal_regret_batch(model, input_ids, layer_idx, kv_positions, baseline_logits, max_batch_size=5)

    max_kl_diff = 0.0
    max_nll_diff = 0.0
    for seq_r, batch_r in zip(sequential, batched):
        assert seq_r.kv_position == batch_r.kv_position
        max_kl_diff = max(max_kl_diff, abs(seq_r.kl - batch_r.kl))
        max_nll_diff = max(max_nll_diff, abs(seq_r.nll_delta - batch_r.nll_delta))
    print(f"measure_causal_regret vs _batch: max |Δkl|={max_kl_diff:.8f} max |Δnll|={max_nll_diff:.8f}")
    # bf16 forward passes aren't bitwise-deterministic between batch=1 and batch=N (different
    # kernel/reduction paths), so allow a small numerical tolerance rather than exact equality.
    assert max_kl_diff < 1e-3, "batched regret diverges too much from sequential"
    assert max_nll_diff < 1e-3, "batched regret diverges too much from sequential"

    ratios = (1.0, 0.75, 0.5, 0.25, 0.125)
    retention_scores = compute_retention_scores(model, input_ids, layer_idx)
    sequential_sweep = []
    for ratio in ratios:
        sequential_sweep.extend(
            sweep_layer_sensitivity(model, input_ids, baseline_logits, layer_idx, (ratio,), retention_scores=retention_scores)
        )
    batched_sweep = sweep_layer_sensitivity(
        model, input_ids, baseline_logits, layer_idx, ratios, retention_scores=retention_scores
    )

    max_sweep_kl_diff = max(abs(a.kl - b.kl) for a, b in zip(sequential_sweep, batched_sweep))
    print(f"sweep_layer_sensitivity one-ratio-per-call vs all-batched: max |Δkl|={max_sweep_kl_diff:.8f}")
    assert max_sweep_kl_diff < 1e-3

    print("\nbatching correctness check PASSED")


if __name__ == "__main__":
    main()
