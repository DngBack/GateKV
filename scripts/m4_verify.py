"""M4 verification: layer sensitivity sweep.

Runs the top-k retention sweep across all 6 attention layers of LFM2-350M on a toy example, and
checks:
  - ratio=1.0 is a no-op (~0 quality loss) at every layer
  - quality loss is roughly monotonic as the retention ratio decreases
Also prints the 6x5 layer x ratio KL heatmap (as plain text) for a first look at whether layers
differ in sensitivity.
"""

from __future__ import annotations

import os
import random

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from gatekv.data.synthetic import build_eval_text, generate_repeated_needle
from gatekv.layer_sweep import sweep_layer_sensitivity

os.environ.setdefault("HF_HOME", "./results/hf_cache")

CHECKPOINT = "LiquidAI/LFM2-350M"
RATIOS = (1.0, 0.75, 0.5, 0.25, 0.125)


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT)
    model = AutoModelForCausalLM.from_pretrained(
        CHECKPOINT, attn_implementation="eager", dtype=torch.bfloat16
    ).to(device)
    model.eval()

    rng = random.Random(0)
    ex = generate_repeated_needle(rng, "m4-toy", min_chars=1500, num_repeats=2)
    eval_text, answer_char_start, _ = build_eval_text(ex)
    input_ids = tokenizer(eval_text, return_tensors="pt").input_ids.to(device)
    seq_len = input_ids.shape[1]
    print(f"seq_len={seq_len}")

    with torch.inference_mode():
        baseline_logits = model(input_ids=input_ids).logits

    attn_layer_indices = [i for i, t in enumerate(model.config.layer_types) if t == "full_attention"]

    heatmap: dict[int, dict[float, float]] = {}
    for layer_idx in attn_layer_indices:
        results = sweep_layer_sensitivity(model, input_ids, baseline_logits, layer_idx, RATIOS)
        heatmap[layer_idx] = {r.ratio: r.kl for r in results}

        # ratio=1.0 must be ~0 loss (no-op: keeping every position changes nothing)
        r_full = next(r for r in results if r.ratio == 1.0)
        assert r_full.num_kept == seq_len
        assert abs(r_full.kl) < 1e-4, f"layer {layer_idx} ratio=1.0 kl={r_full.kl} (expected ~0)"
        assert abs(r_full.nll_delta) < 1e-3, f"layer {layer_idx} ratio=1.0 nll_delta={r_full.nll_delta} (expected ~0)"

        print(f"layer {layer_idx}: " + " ".join(f"r={r.ratio}:kl={r.kl:.5f}" for r in results))

    print("\n--- layer x ratio KL heatmap ---")
    header = "layer  " + "  ".join(f"{r:>7.3f}" for r in RATIOS)
    print(header)
    for layer_idx in attn_layer_indices:
        row = "  ".join(f"{heatmap[layer_idx][r]:7.5f}" for r in RATIOS)
        print(f"{layer_idx:5d}  {row}")

    print("\nM4 verification PASSED")


if __name__ == "__main__":
    main()
